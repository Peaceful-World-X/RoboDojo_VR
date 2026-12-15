"""Solve both identical X5 models in one cuRobo IK batch."""
import numpy as np
import torch
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.types import GoalToolPose, JointState, Pose
from utils.transformer import calculate_target_pose
from .ik_selection import choose_solution


class DualX5IK:
    def __init__(self, rm, arms, limits, rest, max_jump=.6):
        self.rm, self.arms = rm, arms
        self.limits, self.rest = limits, rest
        self.max_jump = max_jump
        self.planner = rm.ik_solver["x5"]
        p = self.planner
        cfg = InverseKinematicsCfg.create(robot=p.robot_cfg, scene_model=p.scene_model, device_cfg=p.device_cfg,
            num_seeds=32, seed_solver_num_seeds=32, position_tolerance=.001, orientation_tolerance=.02,
            self_collision_check=True, use_cuda_graph=True, max_batch_size=2, multi_env=False, max_goalset=1)
        self.solver = InverseKinematics(cfg)

    def close(self):
        if self.solver is not None:
            self.solver.destroy()
            self.solver = None

    def solve(self, goals, currents):
        sides = ("left", "right")
        values = self._solve(sides, [goals[side] for side in sides], [currents[side] for side in sides])
        return dict(zip(sides, values))

    def solve_pair(self, side, goals, current):
        return self._solve((side, side), goals, (current, current))

    def _solve(self, sides, goals, currents):
        p = self.planner
        positions, quaternions, joints = [], [], []
        for side, target, joints_current in zip(sides, goals, currents):
            transformed = calculate_target_pose(self.arms[side].entity_origin_pose, p.robot_origin_pose, target)
            xyz, quat = p._trans_from_world_to_base(np.asarray(p.robot_origin_pose), np.asarray(transformed))
            positions.append(xyz + np.asarray(p.frame_bias))
            quaternions.append(quat)
            joints.append(p._build_cspace_joint_values(joints_current))
        device = p.device_cfg.device
        goal = GoalToolPose.from_poses({p.ee_link:Pose(position=torch.as_tensor(np.asarray(positions),dtype=torch.float32,device=device),
            quaternion=torch.as_tensor(np.asarray(quaternions),dtype=torch.float32,device=device))},
            ordered_tool_frames=p.tool_frames,num_goalset=1)
        current = JointState.from_position(torch.as_tensor(np.asarray(joints),dtype=torch.float32,device=device),joint_names=p.cspace_joint_names)
        result = self.solver.solve_pose(goal_tool_poses=goal,current_state=current,return_seeds=8)
        flags = result.success.detach().cpu().numpy().reshape(2,-1)
        values = result.js_solution.position.detach().cpu().numpy()
        values = values.reshape(2,-1,values.shape[-1])
        if values.shape[1] != flags.shape[1]:
            raise ValueError("IK success flags and candidates differ")
        names = list(result.js_solution.joint_names)
        indices = [names.index(name) for name in p.active_joints_name]
        out = []
        for i, side in enumerate(sides):
            selected = choose_solution(values[i][:,indices], flags[i], currents[i], self.limits[side], self.rest[side],
                                       max_jump=self.max_jump)
            out.append({"status":"Success", "joint_value":selected} if selected is not None else {"status":"Fail"})
        return out
