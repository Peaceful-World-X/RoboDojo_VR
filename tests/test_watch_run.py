import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "scripts/watch_run.py"
spec = importlib.util.spec_from_file_location("watch_run", PATH)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


class WatchRunTests(unittest.TestCase):
    def test_memory_sample_keeps_available_and_swap(self):
        self.assertEqual(watch.memory_info("MemAvailable: 123 kB\nSwapFree: 456 kB\nBuffers: 1 kB"),
                         {"MemAvailable": 123, "SwapFree": 456})

    def test_blocked_command_is_bounded(self):
        with patch.object(watch.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)):
            self.assertTrue(watch.command(["nvidia-smi"])["timeout"])

    def test_worker_updates_do_not_hide_frozen_main_thread(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "heartbeat.json"
            path.write_text(json.dumps({"monotonic_ns": 100_000_000_000,
                                        "main_progress_monotonic_ns": 1_000_000_000,
                                        "active": {"main": [{"stage": "render", "timeout_s": 30}]}}))
            value = watch.heartbeat_status(path, 100_000_000_000)
            self.assertTrue(value["stalled"])
            self.assertEqual(value["age_s"], 99)

    def test_long_initialization_has_distinct_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "heartbeat.json"
            path.write_text(json.dumps({"monotonic_ns": 1_000_000_000,
                                        "active": {"main": [{"stage": "reset", "timeout_s": 180}]}}))
            self.assertFalse(watch.heartbeat_status(path, 100_000_000_000)["stalled"])
            self.assertTrue(watch.heartbeat_status(path, 200_000_000_000)["stalled"])
            self.assertIn("unavailable", watch.heartbeat_status(path.parent / "missing", 1))


if __name__ == "__main__":
    unittest.main()
