import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "validate_loop", ROOT / "scripts/validate_loop.py")
validate_loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validate_loop)


class ValidateLoopTests(unittest.TestCase):
    def test_unittest_summary_is_parsed_both_ways(self):
        ok = validate_loop.parse_unittest("Ran 12 tests in 1.0s\n\nOK (skipped=2)\n")
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["ran"], 12)
        bad = validate_loop.parse_unittest(
            "Ran 12 tests in 1.0s\n\nFAILED (failures=3, errors=1)\n")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["failures"], 3)
        self.assertEqual(bad["errors"], 1)

    def test_rate_drift_is_first_and_last_decile(self):
        values = [10.0] * 10 + [5.0] * 10
        info = validate_loop.drift(values)
        self.assertEqual(info["first"], 10.0)
        self.assertEqual(info["last"], 5.0)
        self.assertAlmostEqual(info["fraction"], -0.5)
        self.assertIsNone(validate_loop.drift([1.0, 2.0]))

    def test_log_scan_counts_failure_signatures(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.log"
            path.write_text(
                "Invalid PhysX transform\n"
                "malloc(): unaligned tcache chunk detected\n"
                "cavity_sdf prim=/World/x meshes=1 resolution=64\n"
                '{"event": "scene_ready"}\n')
            counts = validate_loop.scan_log(path)
        self.assertEqual(counts["Invalid PhysX transform"], 1)
        self.assertEqual(counts["malloc(): unaligned tcache chunk detected"], 1)
        self.assertEqual(counts["cavity_sdf"], 1)
        self.assertEqual(counts["scene_ready"], 1)

    def test_report_is_written_even_when_a_gate_skips(self):
        result = validate_loop.Result("mock")
        result.skip("another simulator is running").done()
        with tempfile.TemporaryDirectory() as temp:
            payload = validate_loop.write_report(
                Path(temp), [result], type("Args", (), {"run": "x"})(), "2026-01-01T00:00:00")
            self.assertEqual(payload["gates"][0]["status"], "skip")
            self.assertTrue((Path(temp) / "REPORT.md").exists())
            self.assertTrue((Path(temp) / "report.json").exists())
            json.loads((Path(temp) / "report.json").read_text())


if __name__ == "__main__":
    unittest.main()
