import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.buttons import ButtonCommands, untracked_hand
from test_control import frame


class ButtonTests(unittest.TestCase):
    def test_double_click_and_connection_change_do_not_replay(self):
        detector = ButtonCommands()
        p = frame()
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["primary"] = True
        self.assertEqual(detector.update(p), [])
        p["received_monotonic_ns"] += 100_000_000
        p["right"]["buttons"]["primary"] = False
        self.assertEqual(detector.update(p), [])
        p["received_monotonic_ns"] += 100_000_000
        p["right"]["buttons"]["primary"] = True
        self.assertEqual(detector.update(p), ["save"])
        self.assertEqual(detector.update(p), [])
        p["connection_generation"] += 1
        self.assertEqual(detector.update(p), [])
        p["episode_id"] = "new"
        self.assertEqual(detector.update(p), [])

    def test_expired_click_and_invalid_tracking_ignored(self):
        detector = ButtonCommands()
        p = frame()
        detector.update(p)
        p["right"]["buttons"]["secondary"] = True
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["secondary"] = False
        detector.update(p)
        p["received_monotonic_ns"] += 401_000_000
        p["right"]["buttons"]["secondary"] = True
        self.assertEqual(detector.update(p), [])
        p["left"]["valid"] = False
        p["left"]["buttons"]["menu"] = True
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["axis_click"] = True
        self.assertEqual(detector.update(p), ["return_home_right"])

    def test_right_stick_click_returns_home_once(self):
        detector = ButtonCommands()
        p = frame()
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["axis_click"] = True
        self.assertEqual(detector.update(p), ["return_home_right"])
        p["received_monotonic_ns"] += 40_000_000
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["axis_click"] = False
        p["received_monotonic_ns"] += 40_000_000
        self.assertEqual(detector.update(p), [])
        p["right"]["buttons"]["axis_click"] = True
        self.assertEqual(detector.update(p), ["return_home_right"])


class ScreenshotTests(unittest.TestCase):
    def test_invalid_pose_still_accepts_one_stick_click(self):
        detector = ButtonCommands()
        p = frame()
        detector.update(p)
        p["left"]["valid"] = False
        p["right"]["buttons"]["axis_click"] = True
        self.assertEqual(detector.update(p), ["return_home_right"])
        p["received_monotonic_ns"] += 20_000_000
        self.assertEqual(detector.update(p), [])


    def test_left_stick_click_returns_only_the_left_arm(self):
        detector = ButtonCommands()
        p = frame()
        self.assertEqual(detector.update(p), [])
        p["left"]["buttons"]["axis_click"] = True
        self.assertEqual(detector.update(p), ["return_home_left"])
        p["received_monotonic_ns"] += 40_000_000
        self.assertEqual(detector.update(p), [])
        p["left"]["buttons"]["axis_click"] = False
        p["right"]["buttons"]["axis_click"] = True
        p["received_monotonic_ns"] += 40_000_000
        self.assertEqual(detector.update(p), ["return_home_right"])

    def test_origin_identity_is_an_untracked_controller(self):
        self.assertTrue(untracked_hand({"pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}))
        self.assertFalse(untracked_hand({"pose": [0.01, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}))
        self.assertFalse(untracked_hand({"pose": None}))
        self.assertFalse(untracked_hand({}))


class ReturnMotionTests(unittest.TestCase):
    def test_joint_return_is_several_limited_steps(self):
        from robodojo_vr.mapping import approach_joints
        goal = np.array([1.0, -0.5, 0.25, 0.0, 0.1, -0.2])
        current = np.zeros(6)
        samples = [current]
        for _ in range(40):
            current = approach_joints(current, goal, 0.08)
            samples.append(current.copy())
            if np.max(np.abs(current - goal)) < 1e-8:
                break
        self.assertGreater(len(samples), 8)
        np.testing.assert_allclose(samples[-1], goal)
        for before, after in zip(samples, samples[1:]):
            self.assertLessEqual(float(np.max(np.abs(after - before))), 0.080001)
