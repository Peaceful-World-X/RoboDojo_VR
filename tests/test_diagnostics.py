import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.diagnostics import RuntimeProbe


class DiagnosticsTests(unittest.TestCase):
    def test_disabled_probe_does_not_write_or_change_calls(self):
        probe = RuntimeProbe()
        function = lambda value: value + 1
        self.assertIs(probe.wrap("work", function), function)
        with probe.span("work"):
            probe.checkpoint(frames=0)
        probe.close()

    def test_nested_stages_record_failure_and_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diagnostics"
            probe = RuntimeProbe(path, interval_s=0)
            try:
                probe.checkpoint(frames=12, phase="running")
                with self.assertRaisesRegex(ValueError, "test failure"):
                    with probe.span("command.save", critical=True):
                        with probe.span("video.append", critical=True):
                            state = json.loads((path / "heartbeat.json").read_text())
                            stages = next(iter(state["active"].values()))
                            self.assertEqual([s["stage"] for s in stages], ["command.save", "video.append"])
                            self.assertEqual(state["context"]["frames"], 12)
                            raise ValueError("test failure")
            finally:
                probe.close()
            rows = [json.loads(line) for line in (path / "stages.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["event"] == "stage.error" for row in rows), 2)
            self.assertEqual(rows[-1]["event"], "probe.close")
            self.assertEqual(json.loads((path / "heartbeat.json").read_text())["active"], {})
            with self.assertRaises(FileExistsError):
                RuntimeProbe(path)

    def test_native_gil_stall_produces_thread_dump(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diagnostics"
            code = '''
import ctypes,sys
sys.path.insert(0,sys.argv[1])
from robodojo_vr.diagnostics import RuntimeProbe
p=RuntimeProbe(sys.argv[2],timeout_s=.1)
with p.span("native.wait",critical=True):
    ctypes.PyDLL(None).usleep(350000)
p.close()
'''
            result = subprocess.run([sys.executable, "-c", code, str(ROOT / "vr"), str(path)],
                                    text=True, capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Timeout", (path / "threads.log").read_text())
            self.assertIn("native.wait", (path / "stages.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
