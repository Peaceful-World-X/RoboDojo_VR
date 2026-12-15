import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.contact_motion import follow_measured, slide_on_contact, sticking_direction


def pose(xyz):
    return np.array([*xyz, 1, 0, 0, 0], dtype=float)


class ContactMotionTests(unittest.TestCase):
    def test_a_moving_arm_is_not_blocked(self):
        commanded = pose([0.2, 0, 0.8])
        actual = pose([0.16, 0, 0.8])
        previous = pose([0.10, 0, 0.8])
        self.assertIsNone(sticking_direction(commanded, actual, previous))

    def test_a_stopped_arm_reports_the_blocked_direction(self):
        commanded = pose([0.2, 0, 0.8])
        actual = pose([0.16, 0, 0.8])
        direction = sticking_direction(commanded, actual, actual)
        np.testing.assert_allclose(direction, [1, 0, 0], atol=1e-6)

    def test_pressing_further_in_does_not_move_the_target(self):
        surface = pose([0.16, 0, 0.8])
        desired = pose([0.24, 0, 0.8])
        filtered, into = slide_on_contact(desired, surface, np.array([1, 0, 0]))
        self.assertGreater(into, 0)
        np.testing.assert_allclose(filtered[:3], surface[:3], atol=1e-6)

    def test_motion_is_applied_to_the_pose_physics_returned(self):
        measured = pose([0.10, 0.0, 0.80])
        previous = pose([0.10, 0.0, 0.80])
        pressed = pose([0.14, 0.0, 0.80])
        stayed = follow_measured(measured, pressed, previous)
        np.testing.assert_allclose(stayed[:3], [0.14, 0.0, 0.80], atol=1e-6)
        yielded = pose([0.13, 0.0, 0.80])
        slid = pose([0.14, 0.04, 0.80])
        pushed = follow_measured(yielded, slid, pressed)
        np.testing.assert_allclose(pushed[:3], [0.13, 0.04, 0.80], atol=1e-6)

    def test_sliding_and_lifting_keep_moving(self):
        surface = pose([0.16, 0, 0.8])
        normal = np.array([1.0, 0, 0])
        slide, into = slide_on_contact(pose([0.24, 0.05, 0.8]), surface, normal)
        self.assertGreater(into, 0)
        np.testing.assert_allclose(slide[:3], [0.16, 0.05, 0.8], atol=1e-6)
        lift, away = slide_on_contact(pose([0.10, 0, 0.9]), surface, normal)
        self.assertLess(away, 0)
        np.testing.assert_allclose(lift[:3], [0.10, 0, 0.9], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
