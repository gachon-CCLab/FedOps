"""Cross-platform Docker runner for ``fedops run agent-studio``."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple


DEFAULT_IMAGE = "gachonccl/fedops-agent-studio:latest"
DEFAULT_CONTAINER = "fedops-agent-studio"
DEFAULT_STUDIO_PORT = 24368
DEFAULT_BIND_ADDRESS = "0.0.0.0"
AGENT_PORT_START = 24400
AGENT_PORT_END = 24499
DEFAULT_BRIDGE_PORT = 5602
DEFAULT_WORKSPACE = Path.home() / "fedops-workspace"
UV_CACHE_VOLUME = "fedops-agent-studio-uv"


class AgentStudioError(RuntimeError):
    """Expected startup failure with a user-facing explanation."""


def _asset_path(filename: str) -> Path:
    return Path(__file__).resolve().parent / "assets" / filename


def print_banner() -> None:
    logo = _asset_path("fedops_logo_ascii.txt")
    color = (
        sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") != "dumb"
        and os.environ.get("COLORTERM", "").lower() in {"truecolor", "24bit"}
    )
    parts = [
        path.read_text(encoding="utf-8").rstrip()
        for path in (
            logo,
            _asset_path("fedops-agent-studio-ascii.txt"),
        )
        if path.is_file()
    ]
    if color and logo.is_file() and parts:
        # Studio icon: sky blue large tiles, blue small tiles.
        def tile(match):
            block = match.group()
            rgb = "110;193;253" if "▓" in block else "0;108;239"
            return f"\033[38;2;{rgb}m{block.replace('▓', '█')}\033[0m"

        parts[0] = re.sub(r"\S+", tile, parts[0])
    print("\n\n".join(parts) or "FedOps Agent Studio", flush=True)


def _status(label: str, detail: str, state: str = "OK") -> None:
    print("[{:<5}] {:<22} {}".format(state, label, detail), flush=True)


def _run(
    command: Sequence[str],
    *,
    capture: bool = True,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(command),
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        env=env,
        check=False,
    )


def _command_text(command: Iterable[str]) -> str:
    return " ".join(str(part) for part in command)


def _docker_cli() -> str:
    docker = shutil.which("docker")
    if not docker:
        raise AgentStudioError(
            "Docker CLI was not found. Install Docker Desktop or Docker Engine first."
        )
    result = _run([docker, "--version"])
    if result.returncode != 0:
        raise AgentStudioError(
            (result.stderr or result.stdout or "Docker check failed").strip()
        )
    _status("Docker CLI", (result.stdout or "installed").strip())
    return docker


def _daemon_version(docker: str) -> Optional[str]:
    result = _run(
        [docker, "info", "--format", "{{.ServerVersion}}|{{.OSType}}|{{.Architecture}}"]
    )
    if result.returncode != 0:
        return None
    return (result.stdout or "").strip() or None


def _start_docker_application() -> bool:
    system = platform.system()
    if system == "Darwin":
        return _run(["open", "-a", "Docker"]).returncode == 0
    if system == "Windows":
        candidates = [
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Docker"
            / "Docker"
            / "Docker Desktop.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Docker" / "Docker Desktop.exe",
        ]
        executable = next((path for path in candidates if path.is_file()), None)
        if executable:
            subprocess.Popen(
                [str(executable)],
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
            )
            return True
        return False
    if system == "Linux":
        desktop = _run(["systemctl", "--user", "start", "docker-desktop"])
        if desktop.returncode == 0:
            return True
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            return _run(["systemctl", "start", "docker"]).returncode == 0
    return False


def _ensure_daemon(docker: str, start_docker: bool, timeout: int) -> str:
    version = _daemon_version(docker)
    if version:
        _status("Docker Engine", version)
        return version
    _status("Docker Engine", "not reachable", "WAIT")
    if not start_docker or not _start_docker_application():
        raise AgentStudioError(
            "Docker Engine is not running. Start Docker Desktop or Docker Engine and retry."
        )
    _status("Docker Engine", "starting Docker application", "WAIT")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(2)
        version = _daemon_version(docker)
        if version:
            _status("Docker Engine", version)
            return version
    raise AgentStudioError(
        "Docker Engine did not become ready within {} seconds.".format(timeout)
    )


def _image_id(docker: str, image: str) -> Optional[str]:
    result = _run([docker, "image", "inspect", "--format", "{{.Id}}", image])
    return (result.stdout or "").strip() if result.returncode == 0 else None


def _short_digest(value: str) -> str:
    prefix = "sha256:"
    return (value[len(prefix) :] if value.startswith(prefix) else value)[:12]


def _prepare_image(
    docker: str, image: str, pull: bool, dry_run: bool
) -> Tuple[Optional[str], Optional[str]]:
    previous = _image_id(docker, image)
    if dry_run:
        _status(
            "Agent Studio image",
            "would {} {}".format("pull" if pull else "use", image),
            "PLAN",
        )
        return previous, previous
    if pull:
        _status("Agent Studio image", "checking latest {}".format(image), "WAIT")
        result = _run([docker, "pull", image], capture=False)
        if result.returncode != 0:
            if previous:
                _status("Agent Studio image", "update failed; using cached image", "WARN")
                return previous, previous
            raise AgentStudioError("Could not pull Agent Studio image: {}".format(image))
    current = _image_id(docker, image)
    if not current:
        raise AgentStudioError("Agent Studio image is unavailable: {}".format(image))
    _status("Agent Studio image", "ready {} ({})".format(image, _short_digest(current)))
    return previous, current


def _nvidia_runtime_available(docker: str, image: str) -> bool:
    # WSL2 can expose CUDA without registering a named "nvidia" runtime.
    if platform.system() == "Darwin":
        return False
    try:
        result = subprocess.run(
            [docker, "run", "--rm", "--pull=never", "--network=none",
             "--gpus", "all", "--entrypoint", "nvidia-smi", image, "-L"],
            capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "GPU " in result.stdout


def _render_devices():
    if platform.system() != "Linux":
        return []
    devices = []
    for node in sorted(Path("/dev/dri").glob("renderD*")):
        try:
            vendor = (Path("/sys/class/drm") / node.name / "device/vendor").read_text().strip()
        except OSError:
            continue
        if vendor == "0x1002" and Path("/dev/kfd").is_char_device():
            if "/dev/kfd" not in devices:
                devices.append("/dev/kfd")
        elif vendor != "0x8086":
            continue
        if node.is_char_device():
            devices.append(str(node))
    return devices


def _use_nvidia(docker: str, requested: str, image: str = DEFAULT_IMAGE) -> bool:
    available = requested != "cpu" and _nvidia_runtime_available(docker, image)
    if requested == "nvidia" and not available:
        raise AgentStudioError(
            "NVIDIA GPU mode was requested, but Docker has no usable NVIDIA runtime. "
            "Install the NVIDIA Container Toolkit or use --gpu cpu."
        )
    enabled = requested == "nvidia" or (requested == "auto" and available)
    if enabled:
        _status("Container GPU", "NVIDIA runtime exposed with --gpus all")
    elif requested == "auto" and _render_devices():
        _status("Container GPU", "AMD/Intel render devices; verify PyTorch at sync")
    else:
        detail = "CPU mode"
        if platform.system() == "Darwin":
            detail += " (Docker Desktop cannot expose the macOS GPU)"
        _status("Container GPU", detail)
    return enabled


def _runtime_directory() -> Path:
    return Path.home() / ".fedops-agent-studio" / "runtime"


def _bridge_payload(token_file: Path, bridge_port: int) -> Optional[Dict[str, Any]]:
    try:
        token = token_file.read_text(encoding="utf-8").strip()
        request = urllib.request.Request(
            "http://127.0.0.1:{}/health".format(bridge_port),
            headers={"Authorization": "Bearer {}".format(token)},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=1.5) as response:
            if response.status != 200:
                return None
            payload = json.loads(response.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError):
        return None


def _host_bridge_command(
    workspace: Path,
    token_file: Path,
    pid_file: Path,
    log_file: Path,
    bridge_port: int,
    *,
    stop: bool = False,
) -> Sequence[str]:
    command = [
        sys.executable,
        "-m",
        "fedops.agent_studio_host",
        "--workspace",
        str(workspace),
        "--token-file",
        str(token_file),
        "--port",
        str(bridge_port),
        "--pid-file",
        str(pid_file),
    ]
    if stop:
        command.append("--stop")
    else:
        command.extend(["--host", "0.0.0.0", "--daemon", "--log-file", str(log_file)])
    return command


def _port_available(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
    except OSError:
        return False
    return True


def _prepare_host_bridge(
    workspace: Path, dry_run: bool, bridge_port: int, *,
    runtime_dir: Optional[Path] = None,
    token_file: Optional[Path] = None,
    allow_fallback: bool = True,
) -> Tuple[Optional[Path], int]:
    workspace = workspace.expanduser().resolve()
    runtime_dir = runtime_dir or _runtime_directory()
    token_file = token_file or runtime_dir / "host-token"
    pid_file = runtime_dir / "host.pid"
    log_file = runtime_dir / "host.log"
    if dry_run:
        _status("Host integration", "would use authenticated bridge on {}".format(bridge_port), "PLAN")
        return token_file, bridge_port
    runtime_dir.mkdir(parents=True, exist_ok=True)
    payload = _bridge_payload(token_file, bridge_port)
    if payload and payload.get("workspace") == str(workspace) and payload.get("protocolVersion") == 3:
        _status("Host integration", "folder opener and hardware bridge running")
        return token_file, bridge_port
    if pid_file.is_file():
        _run(
            _host_bridge_command(
                workspace, token_file, pid_file, log_file, bridge_port, stop=True
            )
        )
    candidates = [bridge_port]
    candidates.extend(
        candidate
        for candidate in range(DEFAULT_BRIDGE_PORT, DEFAULT_BRIDGE_PORT + 20)
        if allow_fallback and candidate != bridge_port
    )
    for candidate in candidates:
        if not _port_available(candidate):
            continue
        result = _run(
            _host_bridge_command(workspace, token_file, pid_file, log_file, candidate)
        )
        if result.returncode != 0:
            continue
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            payload = _bridge_payload(token_file, candidate)
            if payload and payload.get("workspace") == str(workspace):
                detail = "folder opener and hardware bridge running"
                if candidate != bridge_port:
                    detail += " on fallback port {}".format(candidate)
                _status("Host integration", detail)
                return token_file, candidate
            time.sleep(0.25)
        _run(
            _host_bridge_command(
                workspace, token_file, pid_file, log_file, candidate, stop=True
            )
        )
    _status(
        "Host integration",
        "folder opening is unavailable; inspect {} and run "
        "fedops run agent-studio --repair-host".format(log_file),
        "WARN",
    )
    return None, bridge_port


def _verify_container_bridge(docker: str, container_name: str) -> bool:
    # Keep tokens inside the container; report only a categorized result.
    probe = """
import json, os, socket, urllib.error, urllib.request
from pathlib import Path
url = os.environ.get('STUDIO_FOLDER_OPENER_URL', '')
try:
    if not url:
        raise ValueError('not configured')
    token = Path(os.environ['STUDIO_FOLDER_OPENER_TOKEN_FILE']).read_text().strip()
    req = urllib.request.Request(url.rstrip('/') + '/health', headers={'Authorization': 'Bearer ' + token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=4) as response:
        if response.status != 200 or json.load(response).get('status') != 'ok':
            raise ValueError('invalid health response')
    print('ok')
except urllib.error.HTTPError as error:
    print('authentication' if error.code in (401, 403) else 'http-error')
except (OSError, ValueError, KeyError) as error:
    reason = getattr(error, 'reason', error)
    print('dns' if isinstance(reason, socket.gaierror) else
          'timeout' if isinstance(reason, TimeoutError) else
          'refused' if isinstance(reason, ConnectionRefusedError) else 'unavailable')
"""
    try:
        result = subprocess.run(
            [docker, "exec", container_name, "python", "-c", probe],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=12,
            check=False,
        )
        code = (result.stdout or "").strip() if result.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        code = "unavailable"
    if code == "ok":
        _status("Host connection", "verified from inside the Studio container")
        return True
    reasons = {
        "authentication": "host token was rejected; rerun fedops run agent-studio",
        "dns": "Docker could not resolve host.docker.internal",
        "timeout": "host connection timed out; check the host firewall or VPN",
        "refused": "host connection was refused; the host bridge may have stopped",
        "http-error": "host bridge returned an HTTP error",
    }
    _status("Host connection", reasons.get(code, "host bridge could not be reached"), "WARN")
    _status("Repair command", "fedops run agent-studio --repair-host", "INFO")
    return False


def _repair_host_bridge(docker: str, container_name: str, dry_run: bool) -> int:
    result = _run([docker, "container", "inspect", container_name])
    if result.returncode != 0:
        raise AgentStudioError("Studio container was not found. Run fedops run agent-studio first.")
    try:
        container = json.loads(result.stdout)[0]
        if not container.get("State", {}).get("Running"):
            raise AgentStudioError("Studio is stopped. Start it with fedops run agent-studio.")
        settings = dict(item.split("=", 1) for item in container["Config"]["Env"] if "=" in item)
        mounts = {item["Destination"]: item for item in container["Mounts"]}
        url = urllib.parse.urlsplit(settings.get("STUDIO_FOLDER_OPENER_URL", ""))
        port = url.port
        if url.scheme != "http" or url.hostname != "host.docker.internal" or not port:
            raise ValueError("unsupported bridge URL")
        workspace_mount = mounts["/workspace"]
        token_mount = mounts[settings["STUDIO_FOLDER_OPENER_TOKEN_FILE"]]
        if workspace_mount["Type"] != "bind" or token_mount["Type"] != "bind":
            raise ValueError("bridge mounts must be host directories")
        # Docker Desktop can return VM paths in Mounts.Source. The host display
        # path and canonical host token path survive macOS/Windows translation.
        workspace = Path(settings.get("STUDIO_HOST_WORKSPACE_DIR") or workspace_mount["Source"])
        canonical_token = _runtime_directory() / "host-token"
        token = canonical_token if token_mount["Destination"] == "/run/secrets/agent-studio-host-token" else Path(token_mount["Source"])
        if not workspace.is_dir() or not token.is_file():
            raise ValueError("host workspace or token is missing")
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise AgentStudioError(
            "This container's host integration cannot be repaired in place. "
            "Rerun fedops run agent-studio to recreate its host connection."
        ) from error
    _status("Workspace", str(workspace))
    token_file, _ = _prepare_host_bridge(
        workspace, dry_run, port, runtime_dir=token.parent, token_file=token,
        allow_fallback=False,
    )
    if dry_run:
        return 0
    if token_file is None or not _verify_container_bridge(docker, container_name):
        raise AgentStudioError("Host connection is still unavailable. Check the host bridge log and firewall/VPN.")
    _status("Host integration", "repaired; retry Open Folder in Agent Studio")
    return 0


def build_container_command(
    docker: str,
    *,
    image: str,
    container_name: str,
    workspace: Path,
    studio_port: int,
    token_file: Optional[Path],
    bridge_port: int,
    nvidia: bool,
    render_devices: Sequence[str] = (),
    bind_address: str = DEFAULT_BIND_ADDRESS,
) -> Sequence[str]:
    command = [
        docker,
        "run",
        "-d",
        "--name",
        container_name,
        "--restart",
        "unless-stopped",
        "-p",
        "{}:{}:24368".format(bind_address, studio_port),
        "-p",
        "{}:{}-{}:{}-{}".format(
            bind_address,
            AGENT_PORT_START,
            AGENT_PORT_END,
            AGENT_PORT_START,
            AGENT_PORT_END,
        ),
        "-v",
        "{}:/workspace".format(workspace),
        "--mount",
        "type=volume,source={},target=/var/cache/fedops-uv".format(UV_CACHE_VOLUME),
        "-e",
        "UV_LINK_MODE=copy",
        "-e",
        "UV_CACHE_DIR=/var/cache/fedops-uv/cache",
        "-e",
        "UV_PYTHON_INSTALL_DIR=/var/cache/fedops-uv/python",
        "-e",
        "STUDIO_HOST_WORKSPACE_DIR={}".format(workspace),
    ]
    if platform.system() == "Linux":
        command.extend(["--add-host", "host.docker.internal:host-gateway"])
    if nvidia:
        command.extend(["--gpus", "all"])
    for device in render_devices:
        command.extend(["--device", device])
    if token_file is not None:
        command.extend(
            [
                "-v",
                "{}:/run/secrets/agent-studio-host-token:ro".format(token_file),
                "-e",
                "STUDIO_FOLDER_OPENER_URL=http://host.docker.internal:{}".format(
                    bridge_port
                ),
                "-e",
                "STUDIO_FOLDER_OPENER_TOKEN_FILE=/run/secrets/agent-studio-host-token",
            ]
        )
    command.append(image)
    return command


def _replace_container(docker: str, container_name: str, dry_run: bool) -> None:
    if dry_run:
        _status("Existing container", "would replace {}".format(container_name), "PLAN")
        return
    inspect = _run([docker, "container", "inspect", container_name])
    if inspect.returncode != 0:
        return
    _status("Existing container", "stopping {}".format(container_name), "WAIT")
    _run([docker, "stop", "--timeout", "10", container_name])
    removed = _run([docker, "rm", container_name])
    if removed.returncode != 0:
        detail = (removed.stderr or removed.stdout or "unknown error").strip()
        raise AgentStudioError("Could not replace existing container: {}".format(detail))


def _stop_container(docker: str, container_name: str, dry_run: bool) -> None:
    inspect = _run(
        [docker, "container", "inspect", "--format", "{{.State.Running}}", container_name]
    )
    if inspect.returncode != 0:
        _status(
            "Agent Studio",
            "already stopped; container not found ({})".format(container_name),
            "INFO",
        )
        return
    if (inspect.stdout or "").strip().lower() != "true":
        _status("Agent Studio", "already stopped ({})".format(container_name), "INFO")
        return
    if dry_run:
        _status("Agent Studio", "would stop {}".format(container_name), "PLAN")
        return
    _status("Agent Studio", "stopping {}".format(container_name), "WAIT")
    stopped = _run([docker, "stop", "--timeout", "10", container_name])
    if stopped.returncode != 0:
        detail = (stopped.stderr or stopped.stdout or "unknown error").strip()
        raise AgentStudioError("Could not stop Agent Studio: {}".format(detail))
    state = _run(
        [docker, "container", "inspect", "--format", "{{.State.Running}}", container_name]
    )
    if state.returncode == 0 and (state.stdout or "").strip().lower() == "true":
        raise AgentStudioError("Agent Studio container is still running after the stop request.")
    _status("Agent Studio", "stopped successfully ({})".format(container_name))


def _stop_host_bridge(workspace: Path, bridge_port: int, dry_run: bool) -> None:
    runtime_dir = _runtime_directory()
    token_file = runtime_dir / "host-token"
    pid_file = runtime_dir / "host.pid"
    log_file = runtime_dir / "host.log"
    if not pid_file.is_file():
        _status("Host integration", "already stopped", "INFO")
        return
    if dry_run:
        _status("Host integration", "would stop host bridge", "PLAN")
        return
    result = _run(
        _host_bridge_command(
            workspace, token_file, pid_file, log_file, bridge_port, stop=True
        )
    )
    if result.returncode == 0:
        _status("Host integration", "stopped successfully")
    else:
        detail = (result.stderr or result.stdout or "unknown error").strip()
        _status("Host integration", "could not stop: {}".format(detail), "WARN")


def _remove_previous_image(
    docker: str, previous: Optional[str], current: Optional[str]
) -> None:
    if not previous or previous == current:
        return
    result = _run([docker, "image", "rm", previous])
    if result.returncode == 0:
        _status("Previous image", "removed {}".format(_short_digest(previous)))
    else:
        _status("Previous image", "still referenced; kept safely", "WARN")


def _wait_for_studio(port: int, timeout: int = 45) -> None:
    url = "http://127.0.0.1:{}/api/v1/health".format(port)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=1.5) as response:
                if response.status == 200:
                    _status("Agent Studio", "ready at http://localhost:{}".format(port))
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    raise AgentStudioError(
        "Agent Studio did not become ready within {} seconds.".format(timeout)
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trusted-native-studio", type=Path, metavar="CHECKOUT",
                        help="Run a trusted Studio checkout and its Tasks directly on the host, outside Docker.")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--container-name", default=DEFAULT_CONTAINER)
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    parser.add_argument("--port", type=int, default=DEFAULT_STUDIO_PORT)
    parser.add_argument(
        "--bind-address",
        choices=("0.0.0.0", "127.0.0.1"),
        default=DEFAULT_BIND_ADDRESS,
        help="Docker host bind address; 0.0.0.0 supports localhost and host-network access.",
    )
    parser.add_argument("--gpu", choices=("auto", "cpu", "nvidia"), default="auto")
    parser.add_argument("--no-pull", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-start-docker", action="store_true")
    parser.add_argument("--docker-timeout", type=int, default=120)
    parser.add_argument("--bridge-port", type=int, default=DEFAULT_BRIDGE_PORT)
    parser.add_argument(
        "--repair-host", action="store_true",
        help="Repair and check host folder opening for the running container without restarting Studio.",
    )
    parser.add_argument("--dry-run", action="store_true")


def add_stop_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--container-name", default=DEFAULT_CONTAINER)
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    parser.add_argument("--no-start-docker", action="store_true")
    parser.add_argument("--docker-timeout", type=int, default=120)
    parser.add_argument("--bridge-port", type=int, default=DEFAULT_BRIDGE_PORT)
    parser.add_argument("--dry-run", action="store_true")


def _validate_args(args: argparse.Namespace) -> None:
    for label, value in (("Studio port", args.port), ("Host bridge port", args.bridge_port)):
        if not 1 <= value <= 65535:
            raise AgentStudioError("{} must be between 1 and 65535.".format(label))
    if AGENT_PORT_START <= args.port <= AGENT_PORT_END:
        raise AgentStudioError("Studio port must not overlap Agent serving ports.")
    if args.bridge_port == args.port or AGENT_PORT_START <= args.bridge_port <= AGENT_PORT_END:
        raise AgentStudioError("Host bridge port must not overlap Studio or Agent ports.")


def _auto_mac(args):
    return (platform.system() == "Darwin" and platform.machine().lower() == "arm64"
            and args.gpu == "auto" and not args.repair_host
            and args.image == DEFAULT_IMAGE and args.container_name == DEFAULT_CONTAINER)


def _commands(container=DEFAULT_CONTAINER):
    suffix = "" if container == DEFAULT_CONTAINER else f" --container-name {container}"
    _status("Status command", "fedops status agent-studio" + suffix, "INFO")
    _status("Stop command", "fedops stop agent-studio" + suffix, "INFO")


def _native_mac(args):
    from . import studio_macos as mac

    cache = _runtime_directory().parent / "native"
    port = args.port
    workspace = Path(args.workspace).expanduser().resolve()
    _status("Workspace", str(workspace))
    if args.dry_run:
        _status("Apple Silicon", f"native MPS probe after consent, port {port}; Docker CPU fallback", "PLAN")
        return 0
    try:
        active = mac.running()
        cached = mac.cached_digest(cache)
        digest = cached or mac.DIGEST
        if not args.no_pull:
            _status("Agent Studio image", f"checking latest {DEFAULT_IMAGE}", "WAIT")
            try:
                digest = mac.latest_digest()
            except (OSError, ValueError) as error:
                if not cached:
                    raise AgentStudioError("Cannot check Studio release; no trusted cache available.") from error
                _status("Agent Studio image", "update check failed; using trusted release", "WARN")
            else:
                label = "up to date" if cached == digest else "new release"
                _status("Agent Studio image", f"{label} ({_short_digest(digest)})")
        if active:
            if active["port"] != port or active["workspace"] != str(workspace):
                raise RuntimeError("Another native Studio is running. Run fedops stop agent-studio first.")
            if not mac.healthy(port):
                raise RuntimeError("Native Studio is not responding. Check fedops status agent-studio.")
            _status("Native Studio", f"already running (PID {active['pid']})")
            if digest != cached:
                _status("Update available", "Finish jobs, then run fedops stop agent-studio and fedops run agent-studio", "INFO")
            return _native_ready(port, args.no_browser)
        if not mac.trusted(cache, digest):
            _status("Native Studio", "not authorized; using Docker", "INFO")
            return None
        mac.check_port(port)
        if not shutil.which("uv"):
            raise RuntimeError("Install uv with python -m pip install uv.")
        root = cache / digest.split(":")[1]
        if not (root / ".ready").exists() or not (root / ".venv/bin/python").is_file():
            docker = _docker_cli()
            _ensure_daemon(docker, not args.no_start_docker, args.docker_timeout)
            _status("Native Studio", "preparing verified Studio image and Python environment", "WAIT")
            root = mac.prepare(docker, cache, args.no_pull, digest)
        if not mac.mps_available(root):
            _status("Apple MPS", "compute probe failed; using Docker CPU", "WARN")
            return None
        _status("Apple MPS", "forward/backward probe passed; requires MPS-compatible Tasks")
        _status("Native Studio", "starting in background", "WAIT")
        mac.serve(root, port, workspace)
        if digest != cached:
            mac.remember(cache, digest)
        return _native_ready(port, args.no_browser)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise AgentStudioError(f"{exc} Use --gpu cpu for Docker.") from exc


def _native_ready(port, no_browser):
    from . import studio_macos as mac

    url = f"http://localhost:{port}"
    _status("Agent Studio", "ready at " + url)
    _status("Log file", str(mac.state_directory() / "studio.log"), "INFO")
    if not no_browser and webbrowser.open(url):
        _status("Browser", "opened " + url)
    _commands()
    return 0


def run_agent_studio(args: argparse.Namespace) -> int:
    print_banner()
    try:
        _validate_args(args)
        workspace = Path(args.workspace).expanduser().resolve()
        system = "{} {} ({})".format(
            platform.system(), platform.release(), platform.machine()
        )
        _status("Host", system)
        if getattr(args, "trusted_native_studio", None):
            root = args.trusted_native_studio.expanduser().resolve()
            entry = root / "scripts" / "native_studio.py"
            python = root / ".venv" / "bin" / "python"
            if platform.system() not in ("Darwin", "Linux") or not entry.is_file() or not python.is_file():
                raise AgentStudioError("Native Studio requires a prepared macOS/Linux/WSL checkout and .venv.")
            if args.gpu != "auto" or args.repair_host:
                raise AgentStudioError("Native Studio uses automatic device selection; Docker flags do not apply.")
            command = [str(python), str(entry), "--trust-local-tasks", "--port", str(args.port)]
            command.extend(["--workspace", str(workspace)])
            _status("Native Studio", "Task code will run with your host permissions. Ctrl+C to stop.", "WARN")
            if args.dry_run:
                _status("Native command", _command_text(command), "PLAN")
                return 0
            return subprocess.call(command)
        if _auto_mac(args):
            result = _native_mac(args)
            if result is not None:
                return result
        elif (platform.system() == "Darwin" and args.container_name == DEFAULT_CONTAINER
              and not args.repair_host and not args.dry_run):
            from . import studio_macos as mac
            if mac.running():
                raise AgentStudioError("Native Studio is running. Run fedops stop agent-studio before switching to Docker.")
        docker = _docker_cli()
        _ensure_daemon(docker, not args.no_start_docker, args.docker_timeout)
        if args.repair_host:
            return _repair_host_bridge(docker, args.container_name, args.dry_run)
        _status("Workspace", str(workspace))
        if not args.dry_run:
            workspace.mkdir(parents=True, exist_ok=True)
        previous, current = _prepare_image(
            docker, args.image, not args.no_pull, args.dry_run
        )
        nvidia = _use_nvidia(docker, args.gpu, args.image)
        token_file, active_bridge_port = _prepare_host_bridge(
            workspace, args.dry_run, args.bridge_port
        )
        command = build_container_command(
            docker,
            image=args.image,
            container_name=args.container_name,
            workspace=workspace,
            studio_port=args.port,
            token_file=token_file,
            bridge_port=active_bridge_port,
            nvidia=nvidia,
            render_devices=_render_devices() if not nvidia and args.gpu == "auto" else (),
            bind_address=args.bind_address,
        )
        _replace_container(docker, args.container_name, args.dry_run)
        if args.dry_run:
            _status("Container start", _command_text(command), "PLAN")
            return 0
        started = _run(command)
        if started.returncode != 0:
            detail = (started.stderr or started.stdout or "unknown error").strip()
            raise AgentStudioError("Container start failed: {}".format(detail))
        container_id = (started.stdout or "").strip()
        _status("Container", "started {}".format(container_id[:12]))
        try:
            _wait_for_studio(args.port)
        except AgentStudioError:
            logs = _run([docker, "logs", "--tail", "60", args.container_name])
            detail = (logs.stdout or logs.stderr or "").strip()
            if detail:
                _status("Container logs", detail, "ERROR")
            raise
        _remove_previous_image(docker, previous, current)
        if token_file is not None:
            _verify_container_bridge(docker, args.container_name)
        url = "http://localhost:{}".format(args.port)
        if not args.no_browser:
            webbrowser.open(url)
            _status("Browser", "opened {}".format(url))
        _commands(args.container_name)
        return 0
    except AgentStudioError as error:
        _status("Startup failed", str(error), "ERROR")
        return 1
    except KeyboardInterrupt:
        _status("Startup", "interrupted", "STOP")
        return 130


def status_agent_studio(args: argparse.Namespace) -> int:
    from . import studio_macos as mac

    if platform.system() == "Darwin" and args.container_name == DEFAULT_CONTAINER:
        active = mac.running()
        if active:
            port = active["port"]
            ready = mac.healthy(port)
            _status("Native Studio", f"running (PID {active['pid']}) http://localhost:{port}", "OK" if ready else "WARN")
            _status("Health", "ready" if ready else "not responding", "OK" if ready else "WARN")
            _status("Workspace", active["workspace"])
            _status("Log file", str(mac.state_directory() / "studio.log"), "INFO")
            _commands()
            return 0 if ready else 1
    docker = shutil.which("docker")
    if docker and _daemon_version(docker):
        result = _run([docker, "container", "inspect", "--format",
                       '{{.State.Status}} {{json (index .NetworkSettings.Ports "24368/tcp")}}',
                       args.container_name])
        if result.returncode == 0:
            status, _, ports = result.stdout.strip().partition(" ")
            if status == "running":
                try:
                    port = int(json.loads(ports)[0]["HostPort"])
                except (IndexError, KeyError, TypeError, ValueError):
                    _status("Docker Studio", "running; no published web port", "WARN")
                    return 1
                ready = mac.healthy(port)
                _status("Docker Studio", f"running at http://localhost:{port}")
                _status("Health", "ready" if ready else "not responding", "OK" if ready else "WARN")
                _commands(args.container_name)
                return 0 if ready else 1
            _status("Docker Studio", status, "INFO")
    if args.container_name == DEFAULT_CONTAINER and mac.healthy(DEFAULT_STUDIO_PORT):
        _status("Agent Studio", "unmanaged service found at http://localhost:24368; check the original terminal", "WARN")
        return 1
    _status("Agent Studio", "not running locally", "INFO")
    return 1


def stop_agent_studio(args: argparse.Namespace) -> int:
    try:
        if platform.system() == "Darwin" and args.container_name == DEFAULT_CONTAINER:
            from . import studio_macos as mac
            active = mac.running()
            if active:
                if args.dry_run:
                    _status("Native Studio", f"would stop PID {active['pid']}", "PLAN")
                else:
                    mac.stop(active)
                    _status("Native Studio", "stopped successfully")
                return 0
        workspace = Path(args.workspace).expanduser().resolve()
        docker = _docker_cli()
        _ensure_daemon(docker, not args.no_start_docker, args.docker_timeout)
        _stop_container(docker, args.container_name, args.dry_run)
        _stop_host_bridge(workspace, args.bridge_port, args.dry_run)
        return 0
    except (AgentStudioError, OSError, RuntimeError) as error:
        _status("Stop failed", str(error), "ERROR")
        return 1
    except KeyboardInterrupt:
        _status("Stop", "interrupted", "STOP")
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fedops run agent-studio",
        description="Start FedOps Agent Studio on this device.",
    )
    add_arguments(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_agent_studio(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
