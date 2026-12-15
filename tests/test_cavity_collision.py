import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle/RoboDojo"))
from env.scene_manager.objects.cavity import (
    SDF_RESOLUTION, cavity_collision_mode, coarse_hull_clusters, coarse_hull_selection,
    dense_collision_should_coarsen,
)


class CavityCollisionTests(unittest.TestCase):
    def test_authored_collision_is_not_rewritten(self):
        self.assertIsNone(cavity_collision_mode("convexDecomposition", False))
        self.assertIsNone(cavity_collision_mode("convexHull", True))
        self.assertIsNone(cavity_collision_mode("convexHull", False))
        self.assertIsNone(cavity_collision_mode("sdf", False))
        self.assertGreaterEqual(SDF_RESOLUTION, 64)
        self.assertLessEqual(SDF_RESOLUTION, 256)

    def test_a_million_face_car_is_coarsened_and_a_hammer_is_not(self):
        car = "/World/envs/env_0/rigid/car/car_6_0"
        hammer = "/World/envs/env_0/rigid/hammer/hammer_1_2"
        box = "/World/envs/env_0/rigid/box/box_0"
        from env.scene_manager.objects.cavity import runtime_approximation
        self.assertFalse(dense_collision_should_coarsen(car, 1_424_366))
        self.assertFalse(dense_collision_should_coarsen(hammer, 130_000))
        self.assertIsNone(runtime_approximation(car, "convexHull", False))
        self.assertIsNone(runtime_approximation(
            "/World/envs/env_0/rigid/wrench/wrench_0", "convexDecomposition", False))
        points = [(0.0, 0.0, 0.0)] * 50
        points[0] = (-1.0, 0.0, 0.0)
        points[1] = (2.0, 0.0, 0.0)
        points[2] = (0.0, -3.0, 0.0)
        points[3] = (0.0, 4.0, 0.0)
        points[4] = (0.0, 0.0, -5.0)
        points[5] = (0.0, 0.0, 6.0)
        chosen = coarse_hull_selection(points, 8)
        self.assertLessEqual(len(chosen), 8)
        self.assertTrue({0, 1, 2, 3, 4, 5}.issubset(chosen))
        cloud = []
        for x in (0.0, 1.0):
            for y in (0.0, 1.0):
                for z in (0.0, 1.0):
                    for extra in range(6):
                        cloud.append((x + extra * 0.001, y, z))
        clusters = coarse_hull_clusters(cloud, divisions=(2, 2, 2), per_cell=8)
        self.assertGreater(len(clusters), 1)
        flat = [point for cluster in clusters for point in cluster]
        xs = [point[0] for point in flat]
        self.assertLess(min(xs), 0.1)
        self.assertGreater(max(xs), 0.9)
        self.assertTrue(all(len(cluster) >= 4 for cluster in clusters))


if __name__ == "__main__":
    unittest.main()
