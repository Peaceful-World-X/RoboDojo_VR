import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle/RoboDojo/env/scene_manager/objects"))
from link_pose import compose_pose


class LinkPoseTests(unittest.TestCase):
    def test_a_fixed_body_offset_follows_the_root(self):
        # Laptop E_body_1 sits about 7.7 cm toward local -Y.
        child = np.array([0.0, -0.0771, 0.0035, 1.0, 0.0, 0.0, 0.0])
        parent = np.array([0.3, -0.1, 0.8, 1.0, 0.0, 0.0, 0.0])
        pose = compose_pose(parent, child)
        self.assertTrue(np.allclose(pose[:3], [0.3, -0.1771, 0.8035]))
        # 90 degrees about X takes the hinge offset, local -Y, to world -Z.
        quarter = np.array([0.2, 0.0, 0.9, 0.70710678, 0.70710678, 0.0, 0.0])
        stood = compose_pose(quarter, child)
        self.assertAlmostEqual(stood[0], 0.2, places=3)
        self.assertAlmostEqual(stood[1], -0.0035, places=3)
        self.assertAlmostEqual(stood[2], 0.9 - 0.0771, places=3)


if __name__ == "__main__":
    unittest.main()
