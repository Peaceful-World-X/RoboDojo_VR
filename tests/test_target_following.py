import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.controller import X5Controller
from robodojo_vr.mapping import (
    ClutchMapping, angle, limited_tcp, teleop_joint_limits, usable_arm_joints,
)

CFG = json.loads((ROOT / "config/vr.json").read_text())


def controller(batch=False):
    cfg = {**CFG, "vr_to_env_quaternion_wxyz": [1, 0, 0, 0],
           "link6_to_tcp": [0, 0, 0, 1, 0, 0, 0], "translation_scale": 1}
    c = X5Controller.__new__(X5Controller)
    c.config = cfg
    c.arms = {side: SimpleNamespace(arm_name=side+"_arm", gripper_name=side+"_gripper")
              for side in ("left", "right")}
    c.mappings = {side: ClutchMapping(cfg) for side in c.arms}
    c.limits = {side: (np.full(6, -3), np.full(6, 3)) for side in c.arms}
    c.actual = lambda side: (c.targets.get(side, (np.zeros(6), 1))[0].copy(), 1,
                             np.r_[c.targets.get(side, (np.zeros(6), 1))[0][:2], 0, 1, 0, 0, 0],
                             np.zeros(2))
    c.rm = SimpleNamespace(process_name=lambda x: x,
                           solve_ik=lambda tcp, **_: {"status": "Success", "joint_value": np.r_[tcp[:2], np.zeros(4)]})
    c.home_posture = {side: np.zeros(6) for side in c.arms}
    c.rest_posture = {side: np.zeros(6) for side in c.arms}
    c.reset()
    c.batch = None
    if batch:
        c.batch = SimpleNamespace(solve=lambda goals, _: {
            side: c.rm.solve_ik(tcp) for side, tcp in goals.items()})
    return c


def packet():
    hand = {"pose": [0, 0, 0, 1, 0, 0, 0], "valid": True, "grip": 0, "trigger": 0}
    return {side: copy.deepcopy(hand) for side in ("left", "right")}


def engage(c, frame):
    c.action(frame, .04)
    frame["right"]["grip"] = 1
    c.action(frame, .04)


class TargetFollowingTests(unittest.TestCase):
    def test_placeholder_ten_radian_limits_cannot_wind_past_one_turn(self):
        low, high = teleop_joint_limits(np.full(6, -10.0), np.array([10, 10, 10, 10, 10, 3.14]))
        self.assertTrue(np.all(low >= -np.pi))
        self.assertTrue(np.all(high <= np.pi))
        self.assertAlmostEqual(high[-1], 3.14)
        self.assertAlmostEqual(low[0], -2.2)
        self.assertAlmostEqual(high[0], 2.2)
        self.assertAlmostEqual(low[1], -np.pi)

    def test_a_blown_joint_reading_is_not_commanded_to_the_travel_limit(self):
        c, f = controller(), packet()
        engage(c, f)
        held = c.targets["right"][0].copy()
        blown = np.array([0.0, 494846.0, 0.0, 0.0, 0.0, 0.0])
        c.actual = lambda side, blown=blown, controller=c: (
            blown.copy() if side == "right" else controller.targets[side][0].copy(),
            1.0, np.array([0.3, -0.9, 0.9, 1.0, 0.0, 0.0, 0.0]), np.zeros(2))
        _, diagnostic = c.action(f, 0.04)
        self.assertEqual(diagnostic["right"]["ik_status"], "arm_pose_invalid")
        self.assertEqual(c.pose_fault, "right")
        commanded = np.asarray(diagnostic["right"]["commanded_joint"], dtype=float)
        self.assertLess(np.max(np.abs(commanded - held)), 1e-6)
        self.assertLess(np.max(np.abs(commanded)), 3.0)

    def test_reset_does_not_store_a_blown_reading_as_the_hold_target(self):
        c = controller()
        blown = np.array([0.0, 494846.0, 0.0, 0.0, 0.0, 0.0])
        c.actual = lambda side, blown=blown: (
            blown.copy(), 1.0, np.array([0.3, -0.9, 0.9, 1.0, 0.0, 0.0, 0.0]), np.zeros(2))
        c.reset()
        self.assertEqual(c.pose_fault, "right")
        self.assertTrue(np.all(np.isfinite(c.targets["right"][0])))
        self.assertLess(np.max(np.abs(c.targets["right"][0])), 3.0)

    def test_a_small_joint_overshoot_is_clipped_instead_of_pausing(self):
        limits = teleop_joint_limits(np.full(6, -np.pi), np.full(6, np.pi))
        value = limits[1] + 0.027
        clipped = usable_arm_joints(value, limits)
        self.assertIsNotNone(clipped)
        self.assertTrue(np.allclose(clipped, limits[1]))
        blown = value.copy()
        blown[1] = 494846.0
        self.assertIsNone(usable_arm_joints(blown, limits))
        # The doll-task shoulder that walked to -3.10 rad is past the yaw stop.
        backward = np.zeros(6)
        backward[0] = -3.10
        self.assertIsNone(usable_arm_joints(backward, limits))

    def test_reset_opens_the_gripper_even_after_a_closed_episode(self):
        c = controller()
        c.actual = lambda side, controller=c: (
            np.zeros(6), 0.0, np.array([0.3, -0.9, 0.9, 1.0, 0.0, 0.0, 0.0]), np.zeros(2))
        c.reset()
        self.assertEqual(c.targets["left"][1], 1.0)
        self.assertEqual(c.targets["right"][1], 1.0)

    def test_a_blocked_arm_follows_the_measured_pose(self):
        c, f = controller(), packet()
        engage(c, f)
        frozen = np.array([0.30, -0.20, 1.00, 1.0, 0.0, 0.0, 0.0])
        c.actual = lambda side, controller=c, frozen=frozen: (
            controller.targets.get(side, (np.zeros(6), 1))[0].copy(), 1.0,
            frozen.copy(), np.zeros(2))
        f["right"]["pose"] = [0.10, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        states = []
        for _ in range(4):
            _, diagnostic = c.action(f, 0.04)
            states.append(diagnostic["right"]["motion_state"])
        self.assertIn("contact_follow", states)

    def test_a_knocked_arm_rejoins_the_hand_instead_of_walking_away(self):
        c, f = controller(), packet()
        engage(c, f)
        held = c.targets["right"][0].copy()
        knocked = held.copy()
        knocked[1] += 0.7
        # The wrist is still on the commanded hand. Only the joint seed moved.
        wrist = np.asarray(c.previous_tcp["right"], dtype=float).copy()
        c.actual = lambda side, knocked=knocked, wrist=wrist, controller=c: (
            knocked.copy() if side == "right" else controller.targets[side][0].copy(),
            1.0,
            wrist.copy(),
            np.zeros(2),
        )
        _, diagnostic = c.action(f, 0.04)
        self.assertEqual(diagnostic["right"]["ik_status"], "arm_rejoined")
        self.assertTrue(c.mappings["right"].engaged)
        self.assertLess(np.max(np.abs(c.targets["right"][0] - knocked)), 1e-6)
        self.assertGreater(np.max(np.abs(knocked - held)), 0.5)

    def test_a_wrist_that_left_the_hand_is_not_adopted(self):
        c, f = controller(), packet()
        engage(c, f)
        held = c.targets["right"][0].copy()
        flown = held.copy()
        flown[1] += 0.7
        wrist = np.asarray(c.previous_tcp["right"], dtype=float).copy()
        wrist[0] += 0.40
        c.actual = lambda side, flown=flown, wrist=wrist, controller=c: (
            flown.copy() if side == "right" else controller.targets[side][0].copy(),
            1.0,
            wrist.copy(),
            np.zeros(2),
        )
        _, diagnostic = c.action(f, 0.04)
        self.assertEqual(diagnostic["right"]["ik_status"], "arm_left_hand")
        self.assertEqual(diagnostic["right"]["motion_state"], "throw_hold")
        self.assertEqual(c.pose_fault, "right")
        self.assertTrue(c.mappings["right"].engaged)
        commanded = np.asarray(diagnostic["right"]["commanded_joint"], dtype=float)
        self.assertLess(np.max(np.abs(commanded - held)), 1e-6)

    def test_rate_limited_actuator_lag_is_not_an_ik_branch_jump(self):
        c, f = controller(), packet()
        engage(c, f)
        # This test checks the joint-speed limit. Report the commanded TCP so a
        # joint that has not caught up is not treated as contact with an object.
        def actual(side, controller=c):
            joints, grip = controller.targets[side]
            tcp = controller.previous_tcp.get(side)
            link = np.array([0., 0, 0, 1, 0, 0, 0]) if tcp is None else np.asarray(tcp, dtype=float).copy()
            return joints.copy(), grip, link, np.zeros(2)
        c.actual = actual
        c.rm.solve_ik = lambda tcp, **_: {"status": "Success", "joint_value": np.r_[10*tcp[0], np.zeros(5)]}
        f["right"]["pose"][0] = .08
        previous_q = c.targets["right"][0].copy()
        for _ in range(20):
            _, d = c.action(f, .04)
            self.assertEqual(d["right"]["ik_status"], "ok")
            current_q = c.targets["right"][0]
            self.assertLessEqual(np.max(np.abs(current_q-previous_q)), CFG["joint_speed_rad_s"]*.04+1e-9)
            previous_q = current_q.copy()
        self.assertAlmostEqual(c.previous_solution["right"][0], .8)
        self.assertEqual(c.ik_failures, 0)

    def test_fast_target_converges_instead_of_latching_rejection(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                c, f = controller(batch), packet()
                engage(c, f)
                f["right"]["pose"][0] = .16
                previous = c.previous_tcp["right"].copy()
                for _ in range(20):
                    _, d = c.action(f, .04)
                    result = d["right"]
                    self.assertEqual(result["ik_status"], "ok")
                    self.assertEqual(c.ik_failures, 0)
                    target = np.asarray(result["target_tcp"])
                    self.assertLessEqual(np.linalg.norm(target[:3]-previous[:3]), CFG["max_tcp_step_m"]+1e-9)
                    previous = target
                self.assertAlmostEqual(c.previous_tcp["right"][0], .16)
                self.assertAlmostEqual(c.targets["right"][0][0], .16, places=5)

    def test_quaternion_step_is_bounded_and_sign_invariant(self):
        previous = np.array([0, 0, 0, 1, 0, 0, 0])
        target = np.array([.2, .1, 0, np.cos(.5), 0, 0, np.sin(.5)])
        signed = target.copy(); signed[3:] *= -1
        result, limited = limited_tcp(target, previous, .04, .35)
        other, _ = limited_tcp(signed, previous, .04, .35)
        self.assertTrue(limited)
        self.assertAlmostEqual(np.linalg.norm(result[:3]), .04)
        self.assertAlmostEqual(angle(previous[3:], result[3:]), .35)
        self.assertAlmostEqual(np.linalg.norm(result[3:]), 1)
        np.testing.assert_allclose(result, other)

    def test_small_target_is_unchanged_and_invalid_limits_fail(self):
        previous = [0, 0, 0, 1, 0, 0, 0]
        target = [.01, 0, 0, 1, 0, 0, 0]
        result, limited = limited_tcp(target, previous, .04, .35)
        self.assertFalse(limited)
        np.testing.assert_allclose(result, target)
        for limit in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                limited_tcp(target, previous, limit, .35)

    def test_tracking_jump_holds_until_release_and_requires_new_clutch(self):
        c, f = controller(), packet()
        engage(c, f)
        f["right"]["pose"][0] = .5
        before = c.targets["right"][0].copy()
        for _ in range(CFG["ik_failure_pause_ticks"]):
            _, d = c.action(f, .04)
            self.assertEqual(d["right"]["ik_status"], "input_pose_jump")
            np.testing.assert_array_equal(c.targets["right"][0], before)
        self.assertEqual(c.ik_failures, 0)
        f["right"]["grip"] = 0
        c.action(f, .04)
        f["right"]["grip"] = 1
        _, d = c.action(f, .04)
        self.assertEqual(d["right"]["clutch"], "anchored")
        self.assertEqual(d["right"]["ik_status"], "ok")
        np.testing.assert_array_equal(c.targets["right"][0], before)

    def test_unreachable_goal_does_not_advance_accepted_reference(self):
        c, f = controller(), packet()
        engage(c, f)
        previous = c.previous_tcp["right"].copy()
        c.rm.solve_ik = lambda *_, **__: {"status": "Fail"}
        f["right"]["pose"][0] = .1
        for _ in range(CFG["ik_failure_pause_ticks"]):
            _, d = c.action(f, .04)
            self.assertEqual(d["right"]["ik_status"], "unreachable")
            np.testing.assert_array_equal(c.previous_tcp["right"], previous)
            np.testing.assert_array_equal(c.targets["right"][0], np.zeros(6))
        self.assertEqual(c.ik_failures, 0)

    def test_boundary_does_not_pause_and_reverse_or_tangent_moves_without_reclutch(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                c, f = controller(), packet()
                engage(c, f)
                def solve(tcp, **_):
                    if abs(tcp[0]) > .05+1e-7:
                        return {"status":"Fail"}
                    return {"status":"Success", "joint_value":np.r_[tcp[:2],np.zeros(4)]}
                c.rm.solve_ik = solve
                projected = 0
                for _ in range(60):
                    f["right"]["pose"][0] += sign*.02
                    _, d = c.action(f,.04)
                    projected += d["right"]["motion_state"] in ("boundary_hold","boundary_projection")
                    self.assertEqual(c.ik_failures,0)
                    self.assertLessEqual(abs(c.targets["right"][0][0]),.05+1e-7)
                self.assertGreater(projected,10)
                at_limit = c.targets["right"][0][0]
                self.assertGreater(sign*at_limit,.045)
                # Keep pressing outward while moving along the boundary.
                f["right"]["pose"][0] += sign*.02
                f["right"]["pose"][1] += .02
                c.action(f,.04)
                self.assertGreater(c.targets["right"][0][1],.002)
                before = c.targets["right"][0][0]
                f["right"]["pose"][0] -= sign*.02
                c.action(f,.04)
                self.assertLess(sign*c.targets["right"][0][0],sign*before-.002)
                self.assertEqual(f["right"]["grip"],1)
                self.assertEqual(c.ik_failures,0)

    def test_joint_limit_on_one_arm_does_not_block_other_arm_or_gripper(self):
        c,f = controller(),packet();engage(c,f)
        c.limits["right"] = (np.full(6,-.05),np.full(6,.05))
        f["left"]["grip"]=1;c.action(f,.04)
        for _ in range(30):
            f["right"]["pose"][0]+=.02
            f["left"]["pose"][1]+=.01
            f["right"]["trigger"]=.8
            c.action(f,.04)
            self.assertEqual(c.ik_failures,0)
            self.assertLessEqual(c.targets["right"][0][0],.05+1e-7)
        self.assertGreater(c.targets["left"][0][1],.2)
        self.assertLess(c.targets["right"][1],.3)

    def test_invalid_solver_output_still_requests_stop_and_serializes_safely(self):
        c,f=controller(),packet();engage(c,f)
        c.rm.solve_ik=lambda *_,**__: {"status":"Success","joint_value":np.full(6,np.nan)}
        for _ in range(CFG["ik_failure_pause_ticks"]):
            _,d=c.action(f,.04)
            self.assertEqual(d["right"]["ik_status"],"nonfinite_ik")
            self.assertIsNone(d["right"]["ik_solution"])
            json.dumps(d,allow_nan=False)
        self.assertEqual(c.ik_failures,CFG["ik_failure_pause_ticks"])

    def test_one_arm_return_leaves_the_other_arm_where_it_is(self):
        c, _frame = controller(), packet()
        c.home_posture = {side: np.zeros(6) for side in ("left", "right")}
        c.targets["left"] = (np.array([1.0, 0, 0, 0, 0, 0]), 1.0)
        c.targets["right"] = (np.array([0, 1.0, 0, 0, 0, 0]), 1.0)
        c.previous_solution["left"] = c.targets["left"][0].copy()
        c.previous_solution["right"] = c.targets["right"][0].copy()
        self.assertTrue(c.begin_return_home("right"))
        self.assertEqual(c.returning_sides, {"right"})
        for _ in range(5):
            _, diagnostic = c.home_action(0.04)
            self.assertEqual(diagnostic["right"]["motion_state"], "returning")
            self.assertEqual(diagnostic["left"]["motion_state"], "holding")
        self.assertLess(c.targets["right"][0][1], 0.7)
        np.testing.assert_allclose(c.targets["left"][0], np.array([1.0, 0, 0, 0, 0, 0]))


if __name__ == "__main__":
    unittest.main()
