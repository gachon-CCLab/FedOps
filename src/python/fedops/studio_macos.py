"""Run a pinned Studio distribution on macOS without exposing host paths to Docker."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import json
import re
import signal
import uuid


# Never execute a mutable Docker tag or a user-provided image outside Docker.
DIGEST = "sha256:895105d2ce286bf42a44db5cc81f3acc9aeeec1358aa4f4b67c15977a64242a1"
REPOSITORY = "gachonccl/fedops-agent-studio"
AGENT_PORT_MIN = 24500
AGENT_PORT_MAX = 24599


def latest_digest():
    url = f"https://hub.docker.com/v2/repositories/{REPOSITORY}/tags/latest"
    with urllib.request.urlopen(url, timeout=8) as response:
        tag = json.loads(response.read(1024 * 1024))
    if not isinstance(tag, dict) or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(tag.get("digest"))):
        raise ValueError("Invalid Studio image digest")
    images = tag.get("images")
    if not isinstance(images, list) or not any(
        isinstance(i, dict) and i.get("os") == "linux" and i.get("architecture") == "arm64"
        for i in images
    ):
        raise ValueError("Studio release lacks arm64")
    return tag["digest"]


def cached_digest(cache):
    consent = cache / "trusted-release"
    if consent.is_file():
        value = consent.read_text().strip()
        if re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            return value
    return None


def trusted(cache, digest):
    if cached_digest(cache) == digest:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print("Apple GPU detected. Native Studio runs Task code with your Mac permissions, "
          "outside Docker. Only run trusted Tasks. Docker and native Studio share "
          "the selected workspace; Python environments are separate.")
    try:
        answer = input(f"Trust {REPOSITORY}@{digest} for native execution? [y/N] ")
    except EOFError:
        return False
    if answer.strip().lower() not in ("y", "yes"):
        return False
    return True


def remember(cache, digest):
    with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as out:
        out.write(digest + "\n")
    os.replace(out.name, cache / "trusted-release")


def prepare(docker, cache, no_pull, digest):
    image = REPOSITORY + "@" + digest
    root = cache / digest.split(":")[1]
    python = root / ".venv/bin/python"
    if (root / ".ready").exists() and python.is_file():
        return root
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv with python -m pip install uv.")
    if not no_pull:
        subprocess.run([docker, "pull", image], check=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp) / "studio"
        stage.mkdir()
        cid = subprocess.check_output(
            [docker, "create", "--pull=never", image], text=True
        ).strip()
        try:
            subprocess.run([docker, "cp", cid + ":/opt/fedops-agent-studio/.", str(stage)], check=True)
        finally:
            subprocess.run([docker, "rm", "-v", cid], check=True, stdout=subprocess.DEVNULL)
        # Keep the virtual environment at its final path (absolute script shebangs).
        if not root.exists():
            stage.rename(root)
    subprocess.run([uv, "venv", "--python", "3.12", "--allow-existing", str(root / ".venv")], check=True)
    subprocess.run([
        uv, "pip", "install", "--python", str(python), "torch==2.8.0",
        "-r", str(root / "studio-api-requirements.txt"),
        "-r", str(root / "studio-runtime-requirements.txt"),
    ], check=True, env=dict(os.environ, CMAKE_ARGS="-DGGML_METAL=ON"))
    (root / ".ready").touch()
    return root


def mps_available(root):
    check = "import torch; x=torch.ones(1,device='mps',requires_grad=True); x.square().sum().backward(); assert x.grad.item()==2"
    return subprocess.run([str(root / ".venv/bin/python"), "-I", "-c", check],
                          timeout=45, capture_output=True).returncode == 0


def serve(root, port, workspace):
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("STUDIO_FOLDER_OPENER_URL", "STUDIO_FOLDER_OPENER_TOKEN_FILE",
                "UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "STUDIO_BASELINE_CACHE_DIR", "PYTHONHOME"):
        env.pop(key, None)
    env.update(
        PYTHONPATH=os.pathsep.join(str(root / "services" / name / "src")
                                   for name in ("studio-runtime", "studio-api")),
        PYTHONNOUSERSITE="1", STUDIO_HOST="127.0.0.1", STUDIO_PORT=str(port),
        STUDIO_AGENT_PORT_MIN=str(AGENT_PORT_MIN), STUDIO_AGENT_PORT_MAX=str(AGENT_PORT_MAX),
        STUDIO_CORS_ORIGINS=f"http://127.0.0.1:{port},http://localhost:{port}",
        STUDIO_TRUSTED_HOSTS="127.0.0.1,localhost", STUDIO_SESSION_COOKIE=f"studio_native_{port}",
        WORKSPACE_DIR=str(workspace), STUDIO_HOST_WORKSPACE_DIR=str(workspace),
        STUDIO_RUN_HISTORY_DIR=str(workspace / ".fedops-studio/runtime-history"),
        STUDIO_WEB_DIST=str(root / "apps/studio-web/dist"),
    )
    directory = state_directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = directory / "studio.log"
    marker = "--fedops-native-" + uuid.uuid4().hex
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(log, flags, 0o600), "ab") as stream:
        process = subprocess.Popen(
            [str(root / ".venv/bin/python"), "-u", "-m", "studio_api.server", marker],
            env=env, cwd=root, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Native Studio exited during startup. See {log}")
            if healthy(port) and process.poll() is None:
                break
            time.sleep(0.4)
        else:
            raise RuntimeError(f"Native Studio health check timed out. See {log}")
        state = dict(pid=process.pid, port=port, marker=marker, workspace=str(workspace))
        temporary = directory / (marker + ".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(directory / "studio.json")
    except BaseException:
        if process.poll() is None:
            process.terminate()
        raise
    return 0


def state_directory():
    return Path.home() / ".fedops-agent-studio" / "runtime" / "native"


def healthy(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/v1/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def running():
    """Check the detached session and unique launcher argument before signaling any PID."""
    try:
        state = json.loads((state_directory() / "studio.json").read_text())
        pid = state["pid"]
        marker = state["marker"]
        if not isinstance(pid, int) or pid < 2 or not re.fullmatch(r"--fedops-native-[0-9a-f]{32}", marker):
            return None
        if not isinstance(state["port"], int) or not 1024 <= state["port"] <= 65535:
            return None
        if not isinstance(state["workspace"], str) or os.getsid(pid) != pid:
            return None
        result = subprocess.run(["/bin/ps", "-ww", "-p", str(pid), "-o", "command="],
                                capture_output=True, text=True, timeout=3)
        if result.returncode == 0 and result.stdout.rstrip().endswith(" -m studio_api.server " + marker):
            return state
    except (OSError, TypeError, ValueError, KeyError, OverflowError, subprocess.TimeoutExpired):
        pass
    return None


def stop(state):
    if running() != state:
        raise RuntimeError("Native Studio process identity changed; stop cancelled.")
    os.kill(state["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 15
    while running() == state:
        if time.monotonic() >= deadline:
            raise RuntimeError("Native Studio is still stopping. Check fedops status agent-studio.")
        time.sleep(0.25)
    path = state_directory() / "studio.json"
    if path.exists() and json.loads(path.read_text()) == state:
        path.unlink()


def check_port(port):
    if port < 1024 or AGENT_PORT_MIN <= port <= AGENT_PORT_MAX:
        raise RuntimeError("Use an unprivileged native port outside 24500–24599.")
    # Native Studio binds all serving ports at startup, even with a custom --port.
    for candidate in (port, *range(AGENT_PORT_MIN, AGENT_PORT_MAX + 1)):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError as exc:
                if candidate != port:
                    raise RuntimeError(f"Agent serving port {candidate} unavailable. Stop the existing "
                                       "native Studio first; --port only changes the web port.") from exc
                raise RuntimeError(f"Port {port} unavailable. Check http://localhost:{port} "
                                   "and stop the existing Studio before restarting.") from exc
