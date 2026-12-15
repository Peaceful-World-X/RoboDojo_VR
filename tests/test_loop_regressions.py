"""Regressions that showed up on one collector and must stay fixed on A, B, and C."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
sys.path.insert(0, str(ROOT / "bundle/RoboDojo"))
from robodojo_vr.grip_pair import paired_grip_command
from robodojo_vr.mapping import teleop_joint_limits, usable_arm_joints
from env.scene_manager.objects.cavity import (
    cavity_collision_mode, geometry_collision_enabled, runtime_approximation,
)


class LoopRegressionTests(unittest.TestCase):
    def test_a_blown_joint_is_not_clamped_onto_the_backward_stop(self):
        limits = teleop_joint_limits(np.full(6, -10.0), np.full(6, 10.0))
        self.assertTrue(np.all(np.asarray(limits[1]) <= np.pi))
        blown = np.array([0.0, 494846.0, 0.0, 0.0, 0.0, 0.0])
        self.assertIsNone(usable_arm_joints(blown, limits))
        held = np.array([0.2, 1.2, 0.4, 0.0, 0.0, 0.0])
        self.assertTrue(np.allclose(usable_arm_joints(held, limits), held))

    def test_split_gripper_jaws_share_one_opening(self):
        # The pair recorded while stacking blocks: one jaw buried, one thrown out.
        position, velocity, state = paired_grip_command([0.0308, 0.0034], [0.0, 0.0], None)
        self.assertEqual(position[0], position[1])
        # A close advances past the leading jaw. The old mean target left the
        # opening unchanged and could never close on a thin object.
        self.assertLess(position[0], 0.0034)
        self.assertLessEqual(velocity[0], 0.0)
        self.assertLessEqual(velocity[1], 0.0)
        stalled_from = {"mean": state["mean"], "attempted": position[0] - 0.002}
        held, speeds, _ = paired_grip_command([state["mean"], state["mean"]], [0.0, 0.0], stalled_from)
        # A stalled close keeps a preload, so the jaws still squeeze.
        self.assertLess(held[0], state["mean"] - 0.003)
        self.assertEqual(speeds, [0.0, 0.0])

    def test_a_blocked_close_keeps_a_preload_instead_of_freezing(self):
        # First close from a resting jaw: step in by 1.5 mm.
        position, velocity, state = paired_grip_command([0.020, 0.020], [0.0, 0.0], None)
        self.assertAlmostEqual(position[0], 0.0185)
        self.assertEqual(position[0], position[1])
        self.assertLess(velocity[0], 0.0)
        # The jaw did not move, so the next step is a stall. The target stays
        # 4 mm inside the contact: 2300 N/m * 0.004 m is about 9 N per jaw.
        held, speeds, _ = paired_grip_command([0.020, 0.020], [0.0, 0.0],
                                              {"mean": state["mean"], "attempted": position[0]})
        self.assertAlmostEqual(held[0], 0.016)
        self.assertEqual(held[0], held[1])
        self.assertEqual(speeds, [0.0, 0.0])
        self.assertGreater((0.020 - held[0]) * 2300.0, 8.0)

    def test_a_jaw_in_the_pliers_slot_returns_to_the_handle(self):
        # First close still steps past the leading jaw.
        first, _, state = paired_grip_command([0.034, 0.012], [0.0, 0.0], None)
        self.assertEqual(first[0], first[1])
        self.assertLess(first[0], 0.012)
        # That jaw kept diving into the slot. The other stayed on the handle.
        held, speeds, seated = paired_grip_command([0.034, 0.008], [0.0, 0.0], state)
        self.assertEqual(held[0], held[1])
        self.assertAlmostEqual(held[0], 0.030)
        self.assertGreater(held[0], 0.008)
        self.assertTrue(seated["reseat"])
        # Stay on the handle while the slot jaw is still on its way back.
        still, _, later = paired_grip_command([0.034, 0.016], [0.0, 0.0], seated)
        self.assertAlmostEqual(still[0], 0.030)
        self.assertTrue(later["reseat"])
        # A buried jaw whose partner is still closing is the block case.
        buried, _, _ = paired_grip_command(
            [0.026, 0.0034], [0.0, 0.0],
            {"mean": 0.0171, "attempted": 0.0019, "jaws": [0.0308, 0.0034], "reseat": False})
        self.assertLess(buried[0], 0.0034)

    def test_a_jaw_that_still_moves_keeps_closing(self):
        position, velocity, _ = paired_grip_command(
            [0.019, 0.019], [0.0, 0.0], {"mean": 0.020, "attempted": 0.0185})
        self.assertLess(position[0], 0.019)
        self.assertLess(velocity[0], 0.0)

    def test_friction_uses_the_official_static_and_dynamic_defaults(self):
        rigid = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/rigid.py").read_text()
        self.assertIn('get("static_friction", 0.6)', rigid)
        self.assertIn('get("dynamic_friction", 1.5)', rigid)
        self.assertNotIn("friction_pair", rigid)

    def test_authored_decomposition_is_left_on_the_asset(self):
        self.assertIsNone(cavity_collision_mode("convexDecomposition", False))
        self.assertIsNone(cavity_collision_mode("convexHull", True))
        self.assertIsNone(runtime_approximation(
            "/World/envs/env_0/rigid/hammer/hammer_1_27", "convexDecomposition", False))
        self.assertIsNone(runtime_approximation(
            "/World/envs/env_0/rigid/box/box_0_29", "convexDecomposition", False))
        for name in ("rigid.py", "geometry.py", "dynamic.py", "articulation.py"):
            text = (ROOT / "bundle/RoboDojo/env/scene_manager/objects" / name).read_text()
            self.assertNotIn("keep_cavity", text, name)

    def test_static_props_use_the_official_collision_default(self):
        geometry = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/geometry.py").read_text()
        self.assertIn("collision_val if collision_val is not None else False", geometry)
        self.assertFalse(geometry_collision_enabled(None))
        self.assertFalse(geometry_collision_enabled(False))
        self.assertTrue(geometry_collision_enabled(True))

    def test_table_uses_official_decomposition_and_joints_reset(self):
        table = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/table.py").read_text()
        self.assertIn('set_collision_approximation("convexDecomposition")', table)
        self.assertNotIn("convexHull", table)
        articulation = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/articulation.py").read_text()
        self.assertIn("def _dof_drive_targets", articulation)
        self.assertIn("ArticulationAction", articulation)
        self.assertNotIn("keep_cavity", articulation)

    def test_a_stall_does_not_open_the_gripper(self):
        from robodojo_vr.session import pause_keeps_grasp
        self.assertTrue(pause_keeps_grasp("device_disconnected"))
        self.assertTrue(pause_keeps_grasp("input_stale_or_invalid"))
        self.assertFalse(pause_keeps_grasp("operator_paused"))

    def test_liquid_and_cloth_use_the_official_offsets(self):
        fluid = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/fluid.py").read_text()
        garment = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/garment.py").read_text()
        self.assertIn('particle_contact_offset", 0.025', fluid)
        self.assertIn('contact_offset", 0.025', fluid)
        self.assertNotIn("liquid_fit", fluid)
        self.assertIn('contact_offset", 0.01', garment)
        self.assertIn('solver_position_iteration_count", 16', garment)
        self.assertNotIn("CLOTH_SOLVER_ITERS", garment)
        self.assertNotIn("_thicken_cloth", garment)

    def test_camera_window_fills_the_display_without_a_larger_buffer(self):
        from robodojo_vr.side_view import COMPOSITE_H, COMPOSITE_W, HEAD_H, HEAD_W, camera_window_box
        self.assertEqual((HEAD_W, HEAD_H), (640, 480))
        self.assertEqual((COMPOSITE_W, COMPOSITE_H), (1280, 720))
        _x, _y, width, height, picture_w, picture_h = camera_window_box()
        self.assertGreaterEqual(width, COMPOSITE_W)
        self.assertGreaterEqual(height, COMPOSITE_H)
        self.assertGreaterEqual(picture_w, COMPOSITE_W)
        self.assertGreaterEqual(picture_h, COMPOSITE_H)


if __name__ == "__main__":
    unittest.main()
