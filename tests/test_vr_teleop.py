import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "vr-teleop.sh"


FAKE_VR = r'''#!/usr/bin/env bash
set -eu
printf '%s\n' "$@" > "$FAKE_ARGS"
if [[ "${FAKE_MODE:-ok}" == fail ]]; then
  printf '%s\n' '{"ok": false, "reason": "synthetic failure"}'
else
  printf '%s\n' '{"ok": true, "saved": true}'
fi
'''


class TeleopWrapperTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        shutil.copy2(WRAPPER, self.root / "vr-teleop.sh")
        (self.root / "vr.sh").write_text(FAKE_VR)
        (self.root / "vr.sh").chmod(0o755)
        self.args = self.root / "args.txt"

    def tearDown(self):
        self.temp.cleanup()

    def run_wrapper(self, *args, **env):
        command_env = os.environ.copy()
        command_env.update({"FAKE_ARGS": str(self.args), **env})
        return subprocess.run(
            [str(self.root / "vr-teleop.sh"), *args],
            cwd=self.root,
            env=command_env,
            text=True,
            capture_output=True,
        )

    def recorded_args(self):
        return self.args.read_text().splitlines()

    def test_control_command_is_preserved_without_extra_arguments(self):
        result = self.run_wrapper("resume")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.recorded_args(), ["control", "resume"])

    def test_save_reject_is_forwarded_after_command_name(self):
        result = self.run_wrapper("save", "--reject")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.recorded_args(), ["control", "save", "--reject"])

    def test_operator_failure_returns_nonzero(self):
        result = self.run_wrapper("pause", FAKE_MODE="fail")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.recorded_args(), ["control", "pause"])
        self.assertIn("未成功完成", result.stdout)

    def test_monitor_refuses_when_script_owned_input_is_alive(self):
        fake_argv0 = f"{self.root}/host-env/bin/python -m robodojo_vr_input bridge --source real"
        process = subprocess.Popen(
            ["bash", "-c", "exec -a \"$0\" sleep 30", fake_argv0],
            start_new_session=True,
        )
        try:
            (self.root / "logs").mkdir()
            (self.root / "logs" / "teleop-input.pid").write_text(str(process.pid))
            result = self.run_wrapper("monitor", "1")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("不能同时启动 monitor", result.stdout)
        finally:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
