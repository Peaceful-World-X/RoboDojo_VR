import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.fast_settle import settle_or_reset
from robodojo_vr.gripper_hold import install, open_gripper_joint, refresh


class GripperHoldTests(unittest.TestCase):
    def test_live_contact_is_left_official(self):
        path = ROOT / "vr/robodojo_vr/gripper_hold.py"
        module = ast.parse(path.read_text())
        bodies = {}
        for node in module.body:
            if isinstance(node, ast.FunctionDef) and node.name in {"install", "refresh"}:
                bodies[node.name] = ast.dump(node)
        self.assertEqual(set(bodies), {"install", "refresh"})
        for name, body in bodies.items():
            self.assertNotIn("_tune_stage", body, name)
            self.assertNotIn("_filter_jaw_pair", body, name)
            self.assertNotIn("_limit_gripper_joints", body, name)
        self.assertEqual(install(type("Env", (), {})()).get("official_contact"), True)
        env = type("Env", (), {"robot_manager": type("RM", (), {"_vr_grip_memory": {"old": 1}})()})()
        self.assertEqual(refresh(env).get("official_contact"), True)
        self.assertEqual(env.robot_manager._vr_grip_memory, {})

    def test_open_gripper_uses_the_high_stop_when_sign_is_positive(self):
        self.assertEqual(open_gripper_joint((-0.01, 0.044), 1), 0.044)
        self.assertEqual(open_gripper_joint((-0.01, 0.044), -1), -0.01)

    def test_an_unstable_scene_resets_and_still_returns(self):
        calls = {"n": 0}

        def attempt():
            calls["n"] += 1
            return False, [0]

        result = settle_or_reset(attempt, attempts=3)
        self.assertFalse(result["stable"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(result["unstable"], [0])

        calls["n"] = 0

        def second():
            calls["n"] += 1
            return calls["n"] == 2, []

        result = settle_or_reset(second, attempts=3)
        self.assertTrue(result["stable"])
        self.assertEqual(result["attempts"], 2)


if __name__ == "__main__":
    unittest.main()
