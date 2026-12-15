import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vr"))
from robodojo_vr.viewport import choose_camera, picture_checksum, picture_difference


class ViewportTests(unittest.TestCase):
    def test_head_camera_is_preferred_after_a_rebuild(self):
        paths = [
            "/World/envs/env_0/Camera_0/cam_left_wrist",
            "/World/envs/env_0/Camera_0/cam_head",
            "/World/VRDisplay/left",
        ]
        self.assertEqual(choose_camera(paths), "/World/envs/env_0/Camera_0/cam_head")
        self.assertEqual(choose_camera(["/World/robot0/camera"]), "/World/robot0/camera")
        self.assertIsNone(choose_camera([]))

    def test_checksum_changes_when_the_picture_changes(self):
        still = np.zeros((64, 64, 3), dtype=np.uint8)
        moved = still.copy()
        moved[0, 0] = 255
        self.assertEqual(picture_checksum(still), picture_checksum(still.copy()))
        self.assertNotEqual(picture_checksum(still), picture_checksum(moved))
        self.assertIsNone(picture_checksum(None))

    def test_a_frozen_frame_has_no_pixel_change(self):
        still = np.zeros((32, 32, 3), dtype=np.uint8)
        same = picture_difference(still, still.copy())
        self.assertEqual(same["changed_fraction"], 0.0)
        moved = still.copy()
        moved[:, :8] = 255
        changed = picture_difference(still, moved)
        self.assertGreater(changed["changed_fraction"], 0.2)
