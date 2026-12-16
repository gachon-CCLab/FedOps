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
import webbrowser


# Never execute a mutable Docker tag or a user-provided image outside Docker.
DIGEST = "sha256:9cba6327c759b57c1f41d36759861a95b12e203552828c54b0b3428a27bb482b"
IMAGE = "gachonccl/fedops-agent-studio@" + DIGEST
AGENT_PORT_MIN = 24500
AGENT_PORT_MAX = 24599


def trusted(cache):
    consent = cache / "trusted-release"
    if consent.is_file() and consent.read_text().strip() == DIGEST:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print("Apple GPU detected. Native Studio runs Task code with your Mac permissions, "
          "outside Docker. Only run trusted Tasks. Uses ~/fedops-workspace-native "
          "instead of the Docker workspace.")
    try:
        answer = input("Trust this Studio release for native execution? [y/N] ")
    except EOFError:
        return False
    if answer.strip().lower() not in ("y", "yes"):
        return False
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    consent.write_text(DIGEST + "\n")
    return True


def prepare(docker, cache, no_pull):
    root = cache / DIGEST.split(":")[1]
    python = root / ".venv/bin/python"
    if (root / ".ready").exists() and python.is_file():
        return root
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv with python -m pip install uv.")
    if not no_pull:
        subprocess.run([docker, "pull", IMAGE], check=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp) / "studio"
        stage.mkdir()
        cid = subprocess.check_output(
            [docker, "create", "--pull=never", IMAGE], text=True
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


def serve(root, port, no_browser):
    workspace = Path.home() / "fedops-workspace-native"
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
    url = f"http://localhost:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with subprocess.Popen([str(root / ".venv/bin/python"), "-m", "studio_api.server"],
                          env=env, cwd=root) as process:
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Native Studio exited during startup.")
                try:
                    with opener.open(f"http://127.0.0.1:{port}/api/v1/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.4)
            else:
                raise RuntimeError("Native Studio health check timed out.")
            print(f"Native Studio: {url} · {workspace} · Ctrl+C to stop", flush=True)
            if not no_browser:
                webbrowser.open(url)
            return process.wait()
        finally:
            if process.poll() is None:
                process.terminate()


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
