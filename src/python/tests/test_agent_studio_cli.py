import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

from fedops import agent_studio_host, agent_studio_runner
from fedops.cli import build_parser


class AgentStudioCliTest(unittest.TestCase):
    def test_docker_hosts_pull_before_replacing_container(self):
        r = agent_studio_runner
        for system in ("Linux", "Windows", "Darwin"):
            args = build_parser().parse_args(["run", "agent-studio", "--no-browser"])
            calls = []
            with (
                self.subTest(system=system),
                patch.object(r.platform, "system", return_value=system),
                patch.object(r.platform, "machine", return_value="x86_64"),
                patch.object(r, "print_banner"), patch.object(Path, "mkdir"),
                patch.object(r, "_docker_cli", return_value="docker"),
                patch.object(r, "_ensure_daemon"), patch.object(r, "_use_nvidia", return_value=True),
                patch.object(r, "_prepare_host_bridge", return_value=(None, 0)),
                patch.object(r, "_image_id", return_value="image"),
                patch.object(r, "_run", side_effect=lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "id")),
                patch.object(r, "_replace_container", side_effect=lambda *a: calls.append("replace")),
                patch.object(r, "_wait_for_studio"), patch.object(r, "_remove_previous_image"),
                patch("fedops.studio_macos.running", return_value=None),
            ):
                self.assertEqual(r.run_agent_studio(args), 0)
                self.assertEqual(calls[:2], [["docker", "pull", r.DEFAULT_IMAGE], "replace"])
                self.assertEqual(calls[2][-1], r.DEFAULT_IMAGE)

    def test_native_update_uses_new_digest_and_remembers_only_after_start(self):
        from fedops import studio_macos as mac
        r = agent_studio_runner
        args = build_parser().parse_args(["run", "agent-studio", "--no-browser"])
        new = "sha256:" + "b" * 64
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "_runtime_directory", return_value=Path(tmp) / "runtime"),
            patch.object(mac, "latest_digest", return_value=new) as lookup,
            patch.object(mac, "running", return_value=None),
            patch.object(mac, "trusted", return_value=True),
            patch.object(mac, "check_port"), patch.object(mac.shutil, "which", return_value="uv"),
            patch.object(r, "_docker_cli", return_value="docker"), patch.object(r, "_ensure_daemon"),
            patch.object(mac, "prepare") as prepare, patch.object(mac, "mps_available", return_value=True),
            patch.object(mac, "serve", side_effect=RuntimeError("failed")) as serve,
        ):
            cache = Path(tmp) / "native"
            cache.mkdir()
            mac.remember(cache, mac.DIGEST)
            with self.assertRaises(r.AgentStudioError):
                r._native_mac(args)
            self.assertEqual(mac.cached_digest(cache), mac.DIGEST)
            prepare.assert_called_once_with("docker", cache, False, new)
            serve.side_effect = None
            self.assertEqual(r._native_mac(args), 0)
            self.assertEqual(mac.cached_digest(cache), new)
            lookup.side_effect = OSError("offline")
            self.assertEqual(r._native_mac(args), 0)
            prepare.assert_called_with("docker", cache, False, new)
            lookup.reset_mock()
            args.no_pull = True
            self.assertEqual(r._native_mac(args), 0)
            lookup.assert_not_called()
            prepare.assert_called_with("docker", cache, True, new)

    def test_auto_mac_only_for_standard_apple_silicon_launch(self):
        runner = agent_studio_runner
        for system, arch, options, expected in [
            ("Darwin", "arm64", [], True),
            ("Darwin", "arm64", ["--workspace", "custom"], True),
            ("Darwin", "arm64", ["--gpu", "cpu"], False),
            ("Darwin", "arm64", ["--repair-host"], False),
            ("Darwin", "arm64", ["--image", "custom"], False),
            ("Darwin", "x86_64", [], False),
            ("Linux", "arm64", [], False),
            ("Linux", "x86_64", [], False),
            ("Windows", "AMD64", [], False),
        ]:
            args = build_parser().parse_args(["run", "agent-studio", *options])
            with patch.object(runner.platform, "system", return_value=system), patch.object(
                runner.platform, "machine", return_value=arch
            ):
                self.assertEqual(runner._auto_mac(args), expected)

    def test_native_requires_consent_and_a_working_mps_probe(self):
        from fedops import studio_macos as mac
        args = build_parser().parse_args(["run", "agent-studio"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            agent_studio_runner, "_runtime_directory", return_value=Path(tmp) / "runtime"
        ), patch.object(mac, "running", return_value=None), patch.object(
            agent_studio_runner.webbrowser, "open", return_value=False
        ), patch.object(mac, "trusted", return_value=False) as trust, patch.object(
            mac, "check_port"
        ) as port, patch.object(mac, "mps_available", return_value=False) as probe, patch.object(
            mac, "serve", return_value=0
        ) as serve, patch.object(mac.shutil, "which", return_value="uv"), patch.object(
            mac, "latest_digest", return_value=mac.DIGEST
        ):
            self.assertIsNone(agent_studio_runner._native_mac(args))
            port.assert_not_called()
            trust.return_value = True
            root = Path(tmp) / "native" / mac.DIGEST.split(":")[1]
            (root / ".venv/bin").mkdir(parents=True)
            (root / ".venv/bin/python").touch()
            (root / ".ready").touch()
            self.assertIsNone(agent_studio_runner._native_mac(args))
            serve.assert_not_called()
            probe.return_value = True
            self.assertEqual(agent_studio_runner._native_mac(args), 0)
            common = (Path.home() / "fedops-workspace").resolve()
            serve.assert_called_once_with(root, 24368, common)
            for requested in (24368, 24388):
                args = build_parser().parse_args(["run", "agent-studio", "--port", str(requested)])
                self.assertEqual(agent_studio_runner._native_mac(args), 0)
                port.assert_called_with(requested)
                serve.assert_called_with(root, requested, common)
            args.workspace = tmp
            self.assertEqual(agent_studio_runner._native_mac(args), 0)
            serve.assert_called_with(root, 24388, Path(tmp).resolve())

    def test_native_and_docker_use_the_same_workspace_and_history(self):
        from fedops import studio_macos as mac
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            workspace = base / "shared projects"
            with patch.object(mac, "state_directory", return_value=base), patch.object(
                mac.subprocess, "Popen", side_effect=OSError("test only")
            ) as spawn:
                with self.assertRaisesRegex(OSError, "test only"):
                    mac.serve(base, 24368, workspace)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            env = spawn.call_args.kwargs["env"]
            self.assertEqual(env["WORKSPACE_DIR"], str(workspace))
            self.assertEqual(env["STUDIO_HOST_WORKSPACE_DIR"], str(workspace))
            self.assertEqual(env["STUDIO_RUN_HISTORY_DIR"], str(workspace / ".fedops-studio/runtime-history"))
            command = agent_studio_runner.build_container_command(
                "docker", image=agent_studio_runner.DEFAULT_IMAGE, container_name="studio",
                workspace=workspace, studio_port=24368, token_file=None, bridge_port=5602,
                nvidia=False,
            )
            self.assertIn(f"{workspace}:/workspace", command)

    def test_native_status_and_stop_do_not_require_docker(self):
        from fedops import studio_macos as mac
        state = {"pid": 123, "port": 24368, "workspace": "/sample"}
        with patch.object(agent_studio_runner.platform, "system", return_value="Darwin"), patch.object(
            mac, "running", return_value=state
        ), patch.object(mac, "healthy", return_value=True), patch.object(
            mac, "stop"
        ) as stop, patch.object(agent_studio_runner, "_docker_cli", side_effect=AssertionError):
            for command in (["status"], ["stop", "--dry-run"], ["stop"]):
                args = build_parser().parse_args([command[0], "agent-studio", *command[1:]])
                self.assertEqual(args.func(args), 0)
            stop.assert_called_once_with(state)

    def test_stale_native_pid_is_not_signalled(self):
        from fedops import studio_macos as mac
        with patch.object(mac, "running", return_value=None), patch.object(os, "kill") as kill:
            with self.assertRaises(RuntimeError):
                mac.stop({"pid": 123})
            kill.assert_not_called()

    def test_docker_status_uses_published_port_without_starting_docker(self):
        from fedops import studio_macos as mac
        args = build_parser().parse_args(["status", "agent-studio", "--container-name", "test"])
        result = subprocess.CompletedProcess([], 0, 'running [{"HostPort":"24377"}]')
        with patch.object(agent_studio_runner.shutil, "which", return_value="docker"), patch.object(
            agent_studio_runner, "_daemon_version", return_value="test"
        ), patch.object(agent_studio_runner, "_run", return_value=result), patch.object(
            mac, "healthy", return_value=True
        ) as health:
            self.assertEqual(args.func(args), 0)
            health.assert_called_once_with(24377)
            result.stdout = "exited null"
            self.assertEqual(args.func(args), 1)

    def test_healthy_current_bridge_is_reused_without_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with (
                patch.object(
                    agent_studio_runner,
                    "_bridge_payload",
                    return_value={"workspace": str(root), "protocolVersion": 3},
                ),
                patch.object(agent_studio_runner, "_run") as run,
            ):
                token, port = agent_studio_runner._prepare_host_bridge(
                    root, False, 5602, runtime_dir=root
                )
            self.assertEqual((token, port), (root / "host-token", 5602))
            run.assert_not_called()

    def test_older_bridge_is_restarted_after_package_upgrade(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "host.pid").write_text("1234")
            with (
                patch.object(
                    agent_studio_runner,
                    "_bridge_payload",
                    side_effect=[
                        {"workspace": str(root), "protocolVersion": 2},
                        {"workspace": str(root), "protocolVersion": 3},
                    ],
                ),
                patch.object(agent_studio_runner, "_port_available", return_value=True),
                patch.object(
                    agent_studio_runner,
                    "_run",
                    return_value=subprocess.CompletedProcess([], 0, "", ""),
                ) as run,
            ):
                token, port = agent_studio_runner._prepare_host_bridge(
                    root, False, 5602, runtime_dir=root
                )
            self.assertEqual((token, port), (root / "host-token", 5602))
            self.assertEqual(run.call_count, 2)
            self.assertIn("--stop", run.call_args_list[0].args[0])
            self.assertIn("--daemon", run.call_args_list[1].args[0])

    def test_each_os_uses_its_native_folder_opener(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory).resolve()
            for platform in ("darwin", "win32", "linux"):
                with (
                    self.subTest(platform=platform),
                    patch.object(agent_studio_host.sys, "platform", platform),
                    patch.object(
                        agent_studio_host.os, "startfile", create=True
                    ) as startfile,
                    patch.object(
                        agent_studio_host.shutil,
                        "which",
                        return_value="/usr/bin/xdg-open",
                    ),
                    patch.object(agent_studio_host.subprocess, "Popen") as popen,
                ):
                    agent_studio_host.open_directory(target)
                    if platform == "win32":
                        startfile.assert_called_once_with(str(target))
                        popen.assert_not_called()
                    else:
                        executable = (
                            "open" if platform == "darwin" else "/usr/bin/xdg-open"
                        )
                        self.assertEqual(
                            popen.call_args.args[0], [executable, str(target)]
                        )
                        startfile.assert_not_called()

    def test_repair_host_does_not_pull_or_restart_studio(self):
        args = build_parser().parse_args(["run", "agent-studio", "--repair-host"])
        with (
            patch.object(agent_studio_runner, "print_banner"),
            patch.object(Path, "mkdir") as mkdir,
            patch.object(agent_studio_runner, "_docker_cli", return_value="docker"),
            patch.object(agent_studio_runner, "_ensure_daemon"),
            patch.object(
                agent_studio_runner, "_repair_host_bridge", return_value=0
            ) as repair,
            patch.object(agent_studio_runner, "_prepare_image") as pull,
            patch.object(agent_studio_runner, "_replace_container") as restart,
        ):
            self.assertEqual(agent_studio_runner.run_agent_studio(args), 0)
        repair.assert_called_once_with("docker", "fedops-agent-studio", False)
        pull.assert_not_called()
        restart.assert_not_called()
        mkdir.assert_not_called()

    def test_repair_preserves_the_running_containers_workspace_and_fallback_port(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            token = root / "host-token"
            token.write_text("test-token")
            container = {
                "State": {"Running": True},
                "Config": {
                    "Env": [
                        "STUDIO_HOST_WORKSPACE_DIR=" + str(root),
                        "STUDIO_FOLDER_OPENER_URL=http://host.docker.internal:5611",
                        "STUDIO_FOLDER_OPENER_TOKEN_FILE=/run/secrets/agent-studio-host-token",
                    ]
                },
                "Mounts": [
                    {
                        "Type": "bind",
                        "Destination": "/workspace",
                        "Source": "/host_mnt/some-vm-path",
                    },
                    {
                        "Type": "bind",
                        "Destination": "/run/secrets/agent-studio-host-token",
                        "Source": "/host_mnt/token",
                    },
                ],
            }
            result = subprocess.CompletedProcess([], 0, json.dumps([container]), "")
            with (
                patch.object(agent_studio_runner, "_run", return_value=result),
                patch.object(
                    agent_studio_runner, "_runtime_directory", return_value=root
                ),
                patch.object(
                    agent_studio_runner,
                    "_prepare_host_bridge",
                    return_value=(token, 5611),
                ) as prepare,
                patch.object(
                    agent_studio_runner, "_verify_container_bridge", return_value=True
                ),
            ):
                self.assertEqual(
                    agent_studio_runner._repair_host_bridge("docker", "studio", False),
                    0,
                )
            prepare.assert_called_once_with(
                root,
                False,
                5611,
                runtime_dir=root,
                token_file=token,
                allow_fallback=False,
            )

    def test_repair_cannot_fall_back_to_a_port_not_mounted_in_container(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(agent_studio_runner, "_bridge_payload", return_value=None),
                patch.object(
                    agent_studio_runner, "_port_available", return_value=False
                ) as available,
                patch.object(agent_studio_runner, "_run") as run,
            ):
                token, port = agent_studio_runner._prepare_host_bridge(
                    root, False, 5611, runtime_dir=root, allow_fallback=False
                )
            self.assertIsNone(token)
            self.assertEqual(port, 5611)
            available.assert_called_once_with(5611)
            run.assert_not_called()

    def test_slow_hardware_and_system_proxy_do_not_block_host_health(self):
        release = threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            token = root / "token"
            token.write_text("test-token")
            with patch.object(
                agent_studio_host,
                "collect_hardware",
                side_effect=lambda: release.wait(10),
            ):
                server = agent_studio_host.HostBridgeServer(
                    ("127.0.0.1", 0), root, "test-token"
                )
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                try:
                    with patch(
                        "urllib.request.getproxies",
                        return_value={"http": "http://127.0.0.1:1"},
                    ):
                        payload = agent_studio_runner._bridge_payload(
                            token, server.server_port
                        )
                    self.assertEqual(payload["workspace"], str(root.resolve()))
                    self.assertEqual(payload["protocolVersion"], 3)
                finally:
                    release.set()
                    server.shutdown()
                    server.server_close()
                    worker.join(2)

    def test_windows_daemon_is_detached_from_console_and_stdin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = MagicMock(pid=1234)
            process.poll.return_value = None
            with (
                patch.object(agent_studio_host.sys, "platform", "win32"),
                patch.object(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True
                ),
                patch.object(subprocess, "DETACHED_PROCESS", 0x8, create=True),
                patch.object(
                    agent_studio_host.subprocess, "Popen", return_value=process
                ) as popen,
                patch.object(agent_studio_host, "_stop"),
                patch.object(agent_studio_host.time, "sleep"),
            ):
                result = agent_studio_host.main(
                    [
                        "--workspace",
                        str(root),
                        "--token-file",
                        str(root / "token"),
                        "--pid-file",
                        str(root / "host.pid"),
                        "--log-file",
                        str(root / "host.log"),
                        "--daemon",
                    ]
                )
            self.assertEqual(result, 0)
            self.assertEqual(popen.call_args.kwargs["creationflags"], 0x208)
            self.assertEqual(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
            self.assertTrue(popen.call_args.kwargs["close_fds"])

    def test_windows_stop_does_not_use_posix_zero_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            pid = Path(directory) / "host.pid"
            pid.write_text("1234")
            with (
                patch.object(agent_studio_host.sys, "platform", "win32"),
                patch.object(agent_studio_host.os, "kill") as kill,
            ):
                agent_studio_host._stop(pid)
            self.assertEqual(kill.call_count, 1)
            self.assertNotEqual(kill.call_args.args[1], 0)
            self.assertFalse(pid.exists())

    def test_daemon_survives_launcher_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with agent_studio_runner.socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            token, pid = root / "token", root / "host.pid"
            command = [
                sys.executable,
                "-m",
                "fedops.agent_studio_host",
                "--workspace",
                str(root),
                "--token-file",
                str(token),
                "--pid-file",
                str(pid),
                "--log-file",
                str(root / "host.log"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--daemon",
            ]
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=30, check=False
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                for _ in range(100):
                    payload = agent_studio_runner._bridge_payload(token, port)
                    if payload:
                        break
                    agent_studio_runner.time.sleep(0.1)
                self.assertEqual(payload["status"], "ok")
                child_pid = int(pid.read_text())
                if sys.platform != "win32":
                    self.assertEqual(os.getsid(child_pid), child_pid)
            finally:
                agent_studio_host._stop(pid)
                # Windows TerminateProcess returns before inherited log handles
                # close. Do not race TemporaryDirectory cleanup against that.
                if sys.platform == "win32":
                    for attempt in range(50):
                        try:
                            (root / "host.log").unlink(missing_ok=True)
                            break
                        except PermissionError:
                            if attempt == 49:
                                raise
                            agent_studio_runner.time.sleep(0.1)

    def test_cli_registers_agent_studio(self):
        parser = build_parser()

        studio = parser.parse_args(["run", "agent-studio", "--dry-run"])

        self.assertIs(studio.func, agent_studio_runner.run_agent_studio)
        self.assertEqual(studio.image, "gachonccl/fedops-agent-studio:latest")
        self.assertEqual(studio.port, 24368)

    def test_legacy_launcher_target_is_removed(self):
        parser = build_parser()

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["run", "fedops-launcher"])

    def test_agent_studio_stop_mode_is_available(self):
        args = build_parser().parse_args(["stop", "agent-studio"])

        self.assertIs(args.func, agent_studio_runner.stop_agent_studio)

    def test_run_agent_studio_does_not_accept_the_old_stop_option(self):
        parser = build_parser()

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["run", "agent-studio", "--stop"])

    def test_cpu_command_mounts_workspace_agent_ports_and_host_token(self):
        command = agent_studio_runner.build_container_command(
            "docker",
            image="gachonccl/fedops-agent-studio:latest",
            container_name="fedops-agent-studio",
            workspace=Path("/tmp/fedops-workspace"),
            studio_port=24368,
            token_file=Path("/tmp/host-token"),
            bridge_port=5602,
            nvidia=False,
        )

        self.assertIn("0.0.0.0:24368:24368", command)
        self.assertIn("0.0.0.0:24400-24499:24400-24499", command)
        self.assertIn("{}:/workspace".format(Path("/tmp/fedops-workspace")), command)
        self.assertIn(
            "type=volume,source=fedops-agent-studio-uv,target=/var/cache/fedops-uv",
            command,
        )
        self.assertIn("UV_CACHE_DIR=/var/cache/fedops-uv/cache", command)
        self.assertIn(
            "{}:/run/secrets/agent-studio-host-token:ro".format(
                Path("/tmp/host-token")
            ),
            command,
        )
        self.assertNotIn("--gpus", command)

    def test_local_only_bind_address_remains_available(self):
        command = agent_studio_runner.build_container_command(
            "docker",
            image="image",
            container_name="studio",
            workspace=Path("/tmp/workspace"),
            studio_port=24368,
            token_file=None,
            bridge_port=5602,
            nvidia=False,
            bind_address="127.0.0.1",
        )

        self.assertIn("127.0.0.1:24368:24368", command)
        self.assertIn("127.0.0.1:24400-24499:24400-24499", command)

    def test_nvidia_command_exposes_all_gpus(self):
        command = agent_studio_runner.build_container_command(
            "docker",
            image="image",
            container_name="studio",
            workspace=Path("/tmp/workspace"),
            studio_port=24368,
            token_file=None,
            bridge_port=5602,
            nvidia=True,
        )

        self.assertEqual(command[command.index("--gpus") + 1], "all")

    def test_port_validation_rejects_agent_serving_overlap(self):
        args = agent_studio_runner.build_parser().parse_args(["--port", "24400"])

        with self.assertRaises(agent_studio_runner.AgentStudioError):
            agent_studio_runner._validate_args(args)

    def test_host_token_and_hardware_contract_use_no_third_party_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            token_path = Path(directory) / "token"
            first = agent_studio_host.ensure_token(token_path)
            second = agent_studio_host.ensure_token(token_path)

        hardware = agent_studio_host.collect_hardware()
        self.assertEqual(first, second)
        self.assertEqual(hardware["source"], "host")
        self.assertIn("platform", hardware)
        self.assertIn("cpu", hardware)
        self.assertIn("memory", hardware)
        self.assertIn("gpu", hardware)

    def test_studio_tile_colors_only_on_truecolor_terminals(self):
        for tty, disabled in [(True, False), (False, False), (True, True)]:
            output = io.StringIO()
            env = {"COLORTERM": "truecolor", "TERM": "xterm"}
            if disabled:
                env["NO_COLOR"] = "1"
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "stdout", output), patch.object(output, "isatty", return_value=tty):
                agent_studio_runner.print_banner()
            banner = output.getvalue()
            self.assertIn("FedOps Agent Studio", banner)
            if tty and not disabled:
                self.assertIn("\033[38;2;110;193;253m▗▄" + "█" * 16 + "▄▖\033[0m", banner)
                self.assertIn("\033[38;2;0;108;239m▗▄" + "█" * 11 + "▄▖\033[0m", banner)
            else:
                self.assertNotIn("\033", banner)
                self.assertIn("▓" * 20 + "     " + "█" * 15, banner)
                self.assertEqual(banner.splitlines()[7].strip(), "▝▀" + "▓" * 18)
                self.assertEqual(banner.splitlines()[8].strip(), "▓" * 18 + "▄▖")
            self.assertNotIn("░", banner)

    def test_ascii_banner_is_part_of_the_fedops_package(self):
        assets = Path(agent_studio_runner.__file__).parent / "assets"
        logo = assets / "fedops_logo_ascii.txt"
        wordmark = assets / "fedops-agent-studio-ascii.txt"

        self.assertTrue(logo.read_text(encoding="utf-8").strip())
        self.assertIn("agent studio", wordmark.read_text(encoding="utf-8").casefold())


if __name__ == "__main__":
    unittest.main()
