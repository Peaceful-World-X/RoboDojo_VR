import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location("dev_launcher", Path(__file__).resolve().parents[1] / "scripts/dev.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_remote_desktop_encoder_can_coexist_but_other_gpu_jobs_still_block(self):
        paths = {"10": "/opt/todesk/bin/ToDesk_Session", "20": "/opt/conda/envs/robodojo/bin/python"}
        self.assertEqual(launcher.blocking_gpu_processes("10\n20\n", paths.get), ["20"])
        self.assertEqual(launcher.blocking_gpu_processes("10\n", paths.get), [])

    def test_process_name_alone_does_not_allow_a_different_todesk_binary(self):
        self.assertEqual(launcher.blocking_gpu_processes("10", lambda pid: "/tmp/ToDesk_Session"), ["10"])

    def test_unreadable_process_still_blocks(self):
        def unreadable(pid):
            raise PermissionError("Cannot inspect")
        self.assertEqual(launcher.blocking_gpu_processes("10", unreadable), ["10"])

    def test_root_encoder_uses_exact_gpu_reported_path_when_proc_is_unreadable(self):
        def unreadable(pid):
            raise PermissionError("Root process")
        self.assertEqual(launcher.blocking_gpu_processes("10, /opt/todesk/bin/ToDesk_Session", unreadable), [])
        self.assertEqual(launcher.blocking_gpu_processes("10, /tmp/ToDesk_Session", unreadable), ["10"])

    def make_docker_args(self, headless):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        assets = root / "assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "100"
        assets.mkdir(parents=True)
        (assets / "stack_bowls_0.json").write_text("{}")
        args = types.SimpleNamespace(task="stack_bowls", seed=100, layouts="0", run="diag",
                                     purpose="diagnostic", headless=headless, benchmark=True,
                                     no_record=True, seconds=5, render_profile=None)
        cfg = {"assets": root / "assets", "output": root / "output", "cache": root / "cache",
               "image": "robodojo-vr-dev:test", "host_input_port": 60063}
        return temp, args, cfg

    def test_headless_command_has_no_display_mounts_or_host_services(self):
        temp, args, cfg = self.make_docker_args(True)
        try:
            command, run = launcher.docker_command(args, cfg)
            self.assertEqual(run, "diag")
            self.assertIn("--headless", command)
            joined = " ".join(command)
            self.assertNotIn("DISPLAY", joined)
            self.assertNotIn("XAUTHORITY", joined)
            self.assertIn("127.0.0.1:60063:60062", command)
            self.assertNotIn("pc-service", joined)
            self.assertNotIn("robodojo_vr_input", joined)
        finally:
            temp.cleanup()

    def test_diagnostics_is_forwarded_to_simulator(self):
        temp, args, cfg = self.make_docker_args(True)
        try:
            args.diagnostics = True
            command, _ = launcher.docker_command(args, cfg)
            self.assertIn("--diagnostics", command)
        finally:
            temp.cleanup()

    def test_gui_command_has_display_and_xauthority_mounts(self):
        temp, args, cfg = self.make_docker_args(False)
        old_display, old_auth = os.environ.get("DISPLAY"), os.environ.get("XAUTHORITY")
        auth = Path(temp.name) / "xauth"
        auth.write_text("placeholder")
        os.environ["DISPLAY"] = ":0"
        os.environ["XAUTHORITY"] = str(auth)
        try:
            command, _ = launcher.docker_command(args, cfg)
            joined = " ".join(command)
            self.assertIn("DISPLAY=:0", command)
            self.assertIn("XAUTHORITY=/tmp/rdvr.xauth", command)
            self.assertIn("/tmp/.X11-unix", joined)
            self.assertNotIn("robodojo_vr_input", joined)
        finally:
            if old_display is None:
                os.environ.pop("DISPLAY", None)
            else:
                os.environ["DISPLAY"] = old_display
            if old_auth is None:
                os.environ.pop("XAUTHORITY", None)
            else:
                os.environ["XAUTHORITY"] = old_auth
            temp.cleanup()
