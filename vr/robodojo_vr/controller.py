"""Main-thread adapter to the actual X5 model and existing cuRobo IK."""

import numpy as np

from .mapping import (
    ClutchMapping, angle, approach_joints, compose, guarded_joints, limited_tcp, pose,
    teleop_joint_limits, usable_arm_joints,
)
from .contact_motion import follow_measured, sticking_direction
from .target_search import retreat_targets, target_error

BOUNDARY_FAILURES = {"unreachable", "joint_limit", "ik_branch_jump"}
# A wrist this far from the commanded hand has been thrown, not nudged.
# Rejoining there copies the flown joints and the arm stays out.
THROW_TCP_M = 0.12


class X5Controller:
    def __init__(self, env, config):
        self.env, self.config = env, config
        self.rm = env.robot_manager
        arms = [r for r in self.rm.robot_list if getattr(r, "type", None) == "target"]
        self.arms = {}
        self.limits = {}
        self.mappings = {side: ClutchMapping(config) for side in ("left", "right")}
        for side in self.mappings:
            found = [r for r in arms if r.arm_name.startswith(side + "_")]
            if len(found) != 1 or found[0].robot_name != "x5":
                raise ValueError(f"Expected one actual X5 target arm for {side}")
            robot = self.arms[side] = found[0]
            key = self.rm.robot_key[self.rm.robot_list.index(robot)]
            bounds = key.data.joint_pos_limits[0][robot.arm_joint_indices].detach().cpu().numpy()
            if bounds.shape != (6, 2) or not np.isfinite(bounds).all():
                raise ValueError("Missing X5 joint limits")
            # The X5 description allows ±10 rad. Teleop that follows those limits
            # winds the right arm behind the base, and the wrist stays there.
            self.limits[side] = teleop_joint_limits(bounds[:, 0], bounds[:, 1])
        self.pose_fault = None
        self.last_link = {}
        self.last_measured_tcp = {}
        self.rest_posture = {}
        self.home_posture = {}
        for side in self.arms:
            raw = self.actual(side)[0].copy()
            usable = self._usable_arm_joints(side, raw)
            value = np.zeros(6) if usable is None else usable.copy()
            self.rest_posture[side] = value
            self.home_posture[side] = value.copy()
        self.reset()
        self.batch = None
        if config.get("batch_ik", False):
            from .batch_ik import DualX5IK
            self.batch = DualX5IK(self.rm, self.arms, self.limits, self.rest_posture, config["max_solution_jump_rad"])

    def close(self):
        if self.batch:
            self.batch.close()

    def actual(self, side):
        robot = self.arms[side]
        q = np.asarray(self.rm.get_joint(robot, env_idx_list=[0])[0], dtype=float).reshape(-1)
        fingers = np.asarray(self.rm.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=float).reshape(-1)
        link_raw = np.asarray(
            self.rm.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0], dtype=float).reshape(-1)
        bad_joints = q.shape != (6,) or not np.isfinite(q).all()
        bad_fingers = fingers.size == 0 or not np.isfinite(fingers).all()
        bad_link = link_raw.shape != (7,) or not np.isfinite(link_raw).all()
        if bad_joints or bad_fingers or bad_link:
            # A blown-up wrist used to raise here and close the whole simulator.
            self.pose_fault = side
            previous = self.targets.get(side)
            if previous is None or np.asarray(previous[0]).shape != (6,) or not np.isfinite(previous[0]).all():
                q = np.zeros(6)
            else:
                q = np.asarray(previous[0], dtype=float).copy()
            link = self.last_link.get(side, np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]))
            return q, 0.0, link, np.zeros(2)
        low, high = robot.gripper_scale
        grip = (fingers[0] - low) / (high - low)
        if robot.gripper_move["sign"] != 1:
            grip = 1 - grip
        link = pose(link_raw)
        self.last_link[side] = link.copy()
        if self.pose_fault == side:
            self.pose_fault = None
        return q, float(np.clip(grip, 0, 1)), link, fingers

    def hold(self):
        """Keep the current grasp. reset() opens the jaws for a new episode."""
        self.returning_sides = set()
        self.pending_rebases = {}
        self.pose_jump_sides = set()
        self.pose_fault = None
        self.ik_failures = 0
        for side, mapping in self.mappings.items():
            mapping.reset()
            current = self.targets.get(side)
            if current is None:
                measured, grip, _, _ = self.actual(side)
                usable = self._usable_arm_joints(side, measured)
                if usable is None:
                    usable = np.zeros(6)
                    grip = 1.0
                self.targets[side] = (np.asarray(usable, dtype=float).copy(), float(np.clip(grip, 0, 1)))
            self.previous_tcp[side] = None
            self.previous_requested_tcp[side] = None
            self.previous_hand_pose[side] = None

    def reset(self):
        self.returning_sides = set()
        self.targets, self.previous_tcp = {}, {}
        self.previous_requested_tcp = {}
        self.previous_solution = {}
        self.previous_hand_pose = {}
        self.pending_rebases = {}
        self.pose_jump_sides = set()
        self.pose_fault = None
        self.last_link = {}
        self.last_measured_tcp = {}
        self.ik_failures = 0
        memory = getattr(self.rm, "_vr_grip_memory", None)
        if memory is not None:
            # The paired-jaw stall state belongs to the previous episode.
            memory.clear()
        for side, mapping in self.mappings.items():
            mapping.reset()
            q, grip, _, _ = self.actual(side)
            usable = self._usable_arm_joints(side, q)
            if usable is None:
                # reset() used to copy a blown reading straight into the hold
                # target, and the next tick commanded it back to the arm.
                self.pose_fault = side
                fallback = self.home_posture.get(side)
                usable = np.zeros(6) if fallback is None else np.asarray(fallback, dtype=float).copy()
            # A new episode starts open. Reading the measured fingers here
            # kept the previous episode's closed grasp after a task switch.
            self.targets[side] = (usable.copy(), 1.0)
            self.previous_solution[side] = usable.copy()
            self.previous_tcp[side] = None
            self.previous_requested_tcp[side] = None
            self.previous_hand_pose[side] = None

    def capture_home(self):
        """Remember the pose that a recorded return should walk back to."""
        home = dict(self.home_posture)
        for side in self.arms:
            joints = self._usable_arm_joints(side, self.actual(side)[0])
            if joints is None:
                self.pose_fault = side
                # Keep the previous good home. The last command may itself be
                # the blown value that caused the fault.
                continue
            home[side] = joints.copy()
        self.home_posture = home

    @property
    def returning(self):
        return bool(self.returning_sides)

    def begin_return_home(self, side=None):
        """Walk one arm back. The other arm keeps its clutch."""
        sides = (side,) if side else tuple(self.arms)
        for item in sides:
            if item not in self.arms:
                raise ValueError(f"Unknown arm {item}")
        for item in sides:
            if item in self.returning_sides:
                continue
            self.pending_rebases.pop(item, None)
            self.pose_jump_sides.discard(item)
            self.mappings[item].reset()
            measured, grip, _, _ = self.actual(item)
            joints = self._usable_arm_joints(item, measured)
            if joints is None:
                self.pose_fault = item
                current = self.targets.get(item)
                if current is None or self._usable_arm_joints(item, current[0]) is None:
                    continue
                joints = np.asarray(current[0], dtype=float).copy()
                grip = current[1]
            self.targets[item] = (joints.copy(), float(np.clip(grip, 0, 1)))
            self.previous_solution[item] = joints.copy()
            self.previous_tcp[item] = None
            self.previous_requested_tcp[item] = None
            self.previous_hand_pose[item] = None
            self.returning_sides.add(item)
        return any(item in self.returning_sides for item in sides)

    def adopt_measured_home(self, side):
        """After a paused teleport, remember that arm's pose and leave the other alone."""
        measured, grip, _, _ = self.actual(side)
        joints = self._usable_arm_joints(side, measured)
        if joints is None:
            self.pose_fault = side
            current = self.targets.get(side)
            joints = np.zeros(6) if current is None else np.asarray(current[0], dtype=float).copy()
            grip = 0.0 if current is None else current[1]
        self.home_posture[side] = joints.copy()
        self.targets[side] = (joints.copy(), float(np.clip(grip, 0, 1)))
        self.previous_solution[side] = joints.copy()
        self._finish_return(side)

    def _return_step(self, dt):
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0 / float(self.config.get("control_hz", 25))
        dt = min(dt, 0.08)
        return float(self.config.get("return_joint_speed_rad_s", 1.6)) * dt

    def _finish_return(self, side):
        self.returning_sides.discard(side)
        self.mappings[side].reset()
        self.pose_jump_sides.discard(side)
        self.pending_rebases.pop(side, None)
        self.previous_tcp[side] = None
        self.previous_requested_tcp[side] = None
        self.previous_hand_pose[side] = None

    def _command_return(self, side, joint_step):
        actual_q, actual_grip, link, fingers = self.actual(side)
        previous_q, previous_grip = self.targets[side]
        goal = self.home_posture[side]
        joints = approach_joints(previous_q, goal, joint_step, self.limits[side])
        grip = float(np.clip(previous_grip, 0.0, 1.0))
        arrived = float(np.max(np.abs(goal - joints))) <= 0.02
        self.targets[side] = (joints.copy(), grip)
        self.previous_solution[side] = joints.copy()
        result = {
            "clutch": "released", "ik_status": "ok",
            "actual_joint": actual_q.tolist(), "actual_fingers": fingers.tolist(),
            "actual_grip": actual_grip, "actual_link6": link.tolist(),
            "target_tcp": None, "requested_tcp": None, "target_limited": True,
            "commanded_joint": joints.tolist(), "commanded_grip": grip,
            "motion_state": "returned" if arrived else "returning",
        }
        if arrived:
            self._finish_return(side)
        return joints, grip, result

    def home_action(self, dt):
        """Step arms that are returning. Any other arm holds its last target."""
        joint_step = self._return_step(dt)
        action, diagnostic = {}, {}
        for side, robot in self.arms.items():
            if side in self.returning_sides:
                joints, grip, result = self._command_return(side, joint_step)
            else:
                joints, grip = self.targets[side]
                actual_q, actual_grip, link, fingers = self.actual(side)
                result = {
                    "clutch": "released", "ik_status": "hold",
                    "actual_joint": actual_q.tolist(), "actual_fingers": fingers.tolist(),
                    "actual_grip": actual_grip, "actual_link6": link.tolist(),
                    "target_tcp": None, "requested_tcp": None, "target_limited": True,
                    "commanded_joint": joints.tolist(), "commanded_grip": grip,
                    "motion_state": "holding",
                }
            action[self.rm.process_name(robot.arm_name)] = joints
            action[self.rm.process_name(robot.gripper_name)] = [grip]
            diagnostic[side] = result
        return action, diagnostic

    def verify_roundtrip(self):
        result = {}
        batched = None
        if self.batch:
            states = {side:self.actual(side) for side in self.arms}
            batched = self.batch.solve({side:states[side][2].tolist() for side in states},
                                      {side:states[side][0] for side in states})
        for side, robot in self.arms.items():
            q, _, link, _ = self.actual(side)
            tcp = compose(link, self.mappings[side].offset)
            recovered = self.mappings[side].link_target(tcp)
            mapping_error = float(np.max(np.abs(recovered - link)))
            ik = batched[side] if batched else self.rm.solve_ik(recovered.tolist(), env_idx=0, robot=robot)
            error = None
            if ik.get("status") == "Success":
                joints = np.asarray(ik["joint_value"], dtype=float).reshape(-1)
                if joints.shape == (6,) and np.isfinite(joints).all():
                    error = float(np.max(np.abs(joints - q)))
            result[side] = {"status": ik.get("status"), "joint_roundtrip_error_rad": error,
                            "tcp_roundtrip_error": mapping_error, "link6": link.tolist(), "tcp": tcp.tolist()}
            if error is None or error > 0.05 or mapping_error > 1e-8:
                raise RuntimeError(f"X5 IK frame check failed for {side}: {result[side]}")
        return result

    def _guard_result(self, side, ik, previous_q, reference, dt):
        status = ik.get("status", "Fail")
        if status != "Success":
            return previous_q.copy(), status if str(status).startswith("exception:") else "unreachable", None
        solution = np.asarray(ik["joint_value"], dtype=float).reshape(-1)
        q, status = guarded_joints(solution, previous_q, self.limits[side], dt, self.config,
                                   solution_reference=reference)
        finite = solution if solution.shape == (6,) and np.isfinite(solution).all() else None
        return q, status, finite

    def _usable_arm_joints(self, side, measured):
        return usable_arm_joints(measured, self.limits[side])

    def _retreat(self, side, target, actual_tcp, states, previous_q, dt):
        """Try nearby feasible directions; every candidate keeps all guards."""
        mapping, actual_q = self.mappings[side], states[side][0]
        hold = None
        for candidates in retreat_targets(target, actual_tcp):
            links = [mapping.link_target(candidate).tolist() for candidate in candidates]
            if self.batch and hasattr(self.batch, "solve_pair"):
                results = self.batch.solve_pair(side, links, actual_q)
            else:
                results = []
                for link in links:
                    if self.batch:
                        goals = {s:states[s][2].tolist() for s in self.arms}
                        goals[side] = link
                        results.append(self.batch.solve(goals, {s:states[s][0] for s in self.arms})[side])
                    else:
                        results.append(self.rm.solve_ik(link, env_idx=0, robot=self.arms[side]))
            valid = []
            for candidate, ik in zip(candidates, results):
                q, status, solution = self._guard_result(side, ik, previous_q, actual_q, dt)
                if status == "ok":
                    valid.append((target_error(candidate, target), candidate, q, solution))
                elif status not in BOUNDARY_FAILURES:
                    return None, status
            if valid:
                best = min(valid, key=lambda value:value[0])
                if np.linalg.norm(best[1][:3]-actual_tcp[:3]) > 1e-6 or angle(best[1][3:],actual_tcp[3:]) > 1e-5:
                    return best[1:], "ok"
                hold = best if hold is None or best[0] < hold[0] else hold
        return (hold[1:], "ok") if hold is not None else (None, "unreachable")

    def action(self, packet, dt):
        action, diagnostic = {}, {}
        failed = False
        states = {side:self.actual(side) for side in self.arms}
        # Rebase to measured motion on the cycle after projection/hold. This
        # removes outward accumulation without losing the next inward delta.
        for side, previous_hand in list(self.pending_rebases.items()):
            if side in self.returning_sides:
                continue
            mapping = self.mappings[side]
            if mapping.engaged and packet[side]["grip"] > mapping.release:
                tcp = compose(states[side][2], mapping.offset)
                mapping.rebase(previous_hand, tcp)
                self.previous_tcp[side] = tcp.copy()
                self.previous_solution[side] = states[side][0].copy()
        self.pending_rebases = {side: hand for side, hand in self.pending_rebases.items()
                                if side in self.returning_sides}
        mapped = {}
        for side in self.arms:
            if side in self.returning_sides:
                mapped[side] = (None, "returning")
            else:
                mapped[side] = self.mappings[side].update(packet[side], states[side][2])
        requested = {side: value[0] for side, value in mapped.items()}
        bounded = {}
        for side, (tcp, clutch) in mapped.items():
            if clutch == "released":
                self.pose_jump_sides.discard(side)
                self.previous_requested_tcp[side] = None
                self.previous_tcp[side] = None
                self.previous_solution[side] = states[side][0].copy()
                self.previous_hand_pose[side] = None
            if tcp is None:
                continue
            value = self.mappings[side].to_env(packet[side]["pose"])
            previous = self.previous_hand_pose[side]
            # A tracking discontinuity still holds the arm and latches until
            # release. Ordinary hand movement uses the smaller output limits.
            if previous is not None and (
                np.linalg.norm(value[:3] - previous[:3]) > self.config.get("max_input_jump_m", 0.25)
                or angle(value[3:], previous[3:]) > self.config.get("max_input_jump_rad", 1.2)
            ):
                self.pose_jump_sides.add(side)
            self.previous_requested_tcp[side] = tcp.copy()
            self.previous_hand_pose[side] = value.copy()
            if side in self.pose_jump_sides:
                continue
            reference = self.previous_tcp[side]
            if reference is None:
                reference = compose(states[side][2], self.mappings[side].offset)
            bounded[side] = limited_tcp(tcp, reference, self.config["max_tcp_step_m"], self.config["max_tcp_step_rad"])
        batch_results = None
        if self.batch and bounded:
            goals = {side:self.mappings[side].link_target(bounded[side][0]).tolist()
                     if side in bounded else states[side][2].tolist() for side in self.arms}
            try:
                batch_results = self.batch.solve(goals, {
                    side:self.previous_solution[side] if side in bounded else states[side][0]
                    for side in self.arms})
            except Exception as exc:
                batch_results = {side:{"status":f"exception:{type(exc).__name__}"} for side in self.arms}
        for side, robot in self.arms.items():
            mapping = self.mappings[side]
            actual_q, actual_grip, link, fingers = states[side]
            previous_q, previous_grip = self.targets[side]
            hand = packet[side]
            tcp, clutch = mapped[side]
            result = {"clutch": clutch, "ik_status": "hold", "actual_joint": actual_q.tolist(),
                      "actual_fingers": fingers.tolist(), "actual_grip": actual_grip,
                      "actual_link6": link.tolist(), "target_tcp": None,
                      "requested_tcp": requested[side].tolist() if requested[side] is not None else None,
                      "target_limited": False, "motion_state": "holding"}
            q, grip = previous_q, previous_grip
            if self._usable_arm_joints(side, actual_q) is None:
                # Keep the last in-limit command. Clamping the blow-up onto
                # ±π is what folded the right arm behind the base.
                self.pose_fault = side
                q = np.asarray(previous_q, dtype=float).copy()
                grip = float(np.clip(previous_grip, 0, 1))
                self.targets[side] = (q.copy(), grip)
                result["motion_state"] = "physics_hold"
                result["ik_status"] = "arm_pose_invalid"
                action[self.rm.process_name(robot.arm_name)] = q
                action[self.rm.process_name(robot.gripper_name)] = [grip]
                result.update(commanded_joint=q.tolist(), commanded_grip=grip)
                diagnostic[side] = result
                continue
            usable = self._usable_arm_joints(side, actual_q)
            # The shoulder can be knocked off the command while the hand keeps
            # moving. Chasing an IK seed from that pose walks the target away
            # from the hand. Rejoin only while the wrist is still on that hand.
            # On make_toast the right wrist left the hand by about 25 cm and
            # the rejoin copied joint1 3.09 as the new target, so the arm stayed
            # out. Keep the last command and let the drive pull it back.
            if usable is not None and float(np.max(np.abs(usable - np.asarray(previous_q, dtype=float)))) > 0.5:
                q = usable.copy()
                grip = float(np.clip(previous_grip, 0, 1))
                tcp_now = compose(link, mapping.offset)
                commanded_tcp = self.previous_tcp.get(side)
                thrown = (
                    commanded_tcp is not None
                    and float(np.linalg.norm(tcp_now[:3] - np.asarray(commanded_tcp, dtype=float)[:3]))
                    > THROW_TCP_M
                )
                if thrown:
                    # The wrist has already left the hand. Holding the old
                    # target while physics keeps stepping is what wound the
                    # make_toast elbow past one turn. Stop this tick; the
                    # runner pauses instead of pulling across the singularity.
                    q = np.asarray(previous_q, dtype=float).copy()
                    self.targets[side] = (q.copy(), grip)
                    self.pose_fault = side
                    result["motion_state"] = "throw_hold"
                    result["ik_status"] = "arm_left_hand"
                    action[self.rm.process_name(robot.arm_name)] = q
                    action[self.rm.process_name(robot.gripper_name)] = [grip]
                    result.update(commanded_joint=q.tolist(), commanded_grip=grip)
                    diagnostic[side] = result
                    continue
                if mapping.engaged and hand.get("valid") and hand.get("pose") is not None:
                    mapping.rebase(hand, tcp_now)
                    self.previous_tcp[side] = tcp_now.copy()
                    self.previous_hand_pose[side] = mapping.to_env(hand["pose"])
                    self.previous_requested_tcp[side] = tcp_now.copy()
                self.previous_solution[side] = q.copy()
                self.targets[side] = (q.copy(), grip)
                result["motion_state"] = "rejoined"
                result["ik_status"] = "arm_rejoined"
                action[self.rm.process_name(robot.arm_name)] = q
                action[self.rm.process_name(robot.gripper_name)] = [grip]
                result.update(commanded_joint=q.tolist(), commanded_grip=grip)
                diagnostic[side] = result
                continue
            if side in self.returning_sides:
                q, grip, result = self._command_return(side, self._return_step(dt))
                action[self.rm.process_name(robot.arm_name)] = q
                action[self.rm.process_name(robot.gripper_name)] = [grip]
                diagnostic[side] = result
                continue
            measured_tcp = compose(link, mapping.offset)
            previous_measured = self.last_measured_tcp.get(side)
            self.last_measured_tcp[side] = measured_tcp.copy()
            if side in self.pose_jump_sides:
                result["ik_status"] = "input_pose_jump"
                result["motion_state"] = "tracking_hold"
            elif side in bounded:
                tcp, result["target_limited"] = bounded[side]
                result["target_tcp"] = tcp.tolist()
                try:
                    ik = batch_results[side] if batch_results else self.rm.solve_ik(mapping.link_target(tcp).tolist(), env_idx=0, robot=robot)
                    q, status, solution = self._guard_result(side, ik, previous_q, self.previous_solution[side], dt)
                    boundary = status in BOUNDARY_FAILURES
                    if boundary:
                        result["boundary_reason"] = status
                        actual_tcp = compose(link, mapping.offset)
                        selected, status = self._retreat(side, tcp, actual_tcp, states, previous_q, dt)
                        self.pending_rebases[side] = {"pose": list(hand["pose"])}
                        if selected is not None:
                            tcp, q, solution = selected
                            result["target_tcp"] = tcp.tolist()
                            result["motion_state"] = "boundary_projection"
                        else:
                            q = previous_q.copy()
                            result["motion_state"] = "boundary_hold"
                    result["ik_status"] = status
                    result["ik_solution"] = solution.tolist() if solution is not None else None
                    # Workspace/branch/limit rejection is local to this arm.
                    # Only invalid solver output or exceptions request a stop.
                    failed |= status != "ok" and status not in BOUNDARY_FAILURES
                    if status == "ok":
                        # A stopped arm whose target keeps advancing is pressing
                        # on something. Apply the operator's new motion to the
                        # measured pose so the target does not integrate into
                        # the surface, and so the next motion starts where the
                        # arm actually is.
                        reference_tcp = reference if reference is not None else measured_tcp
                        stuck = sticking_direction(tcp, measured_tcp, previous_measured)
                        lag = float(np.linalg.norm(np.asarray(tcp[:3]) - measured_tcp[:3]))
                        if (stuck is not None and not boundary and self.config.get("contact_follow", True)
                                and lag > float(self.config.get("contact_lag_m", 0.006))):
                            self.previous_tcp[side] = follow_measured(measured_tcp, tcp, reference_tcp)
                            result["motion_state"] = "contact_follow"
                        else:
                            self.previous_tcp[side] = tcp.copy()
                        self.previous_solution[side] = solution.copy()
                        if not boundary and result["motion_state"] != "contact_follow":
                            result["motion_state"] = "following"
                except Exception as exc:
                    result["ik_status"] = f"exception:{type(exc).__name__}"
                    failed = True
            elif clutch == "released":
                self.previous_tcp[side] = None
            if tcp is not None and side not in self.pose_jump_sides and result["motion_state"] != "holding":
                step = self.config["gripper_speed_per_s"] * dt
                grip = float(previous_grip + np.clip(1 - hand["trigger"] - previous_grip, -step, step))
            self.targets[side] = (q.copy(), grip)
            action[self.rm.process_name(robot.arm_name)] = q
            action[self.rm.process_name(robot.gripper_name)] = [grip]
            result.update(commanded_joint=q.tolist(), commanded_grip=grip)
            diagnostic[side] = result
        self.ik_failures = self.ik_failures + 1 if failed else 0
        return action, diagnostic
