"""Remove repeated state copies while preserving MetaControl and interpolation.

Enabled only in the independent single-env loop. The official gripper limiter
still runs on each physics step; one CPU snapshot is shared within that step.
"""
from copy import deepcopy
import numpy as np
import torch

from env.robot_manager.control_manager import MetaControl
from .grip_pair import paired_grip_command


def install(env):
    rm = env.robot_manager
    if env.num_envs != 1:
        raise ValueError("VR fast control is defined for one environment")
    cm = rm.control_manager
    original_gripper = rm.get_end_effector_real_val
    cached = {}

    def gripper(robot, env_idx_list=None):
        index = rm.robot_list.index(robot)
        if index in cached:
            return {0: cached[index][robot.gripper_joint_indices].copy()}
        return original_gripper(robot, env_idx_list)

    rm.get_end_effector_real_val = gripper

    def pop(env_idx_list=None):
        indices = [0] if env_idx_list is None else list(env_idx_list)
        if indices != [0] or cm.get_empty(indices):
            raise ValueError("VR control queue is empty or environment differs")
        try:
            values = [key.data.joint_pos[0] for key in rm.robot_key]
            if len(values) > 1 and all(value.shape == values[0].shape and value.device == values[0].device
                                       and value.dtype == values[0].dtype for value in values):
                # One synchronous readback for both X5 arms on each physics
                # step. The limiter still sees each arm's current joint state.
                rows = torch.stack(values).detach().cpu().numpy()
                cached.update((i,row.copy()) for i,row in enumerate(rows))
            else:
                cached.update((i,value.detach().cpu().numpy().copy()) for i,value in enumerate(values))
            raw = cm.control_queue[0].pop()
            resolved = raw.get_action(rm, 0)
            for name in rm.get_robot_obs_name():
                if resolved[name] is None:
                    resolved[name] = deepcopy(cm.prev_control[0][name])
            meta = MetaControl(resolved)
            # Match update_prev_control's second limiter evaluation, including
            # support-arm commands inherited from prev_control.
            final = meta.get_action(rm, 0)
            cm.prev_control[0] = deepcopy(final)
            meta._vr_resolved = final
            return [meta]
        finally:
            cached.clear()

    cm.pop = pop
    groups = {}
    for i, robot in enumerate(rm.robot_list):
        if robot.robot_type == "arm":
            arm = rm.robot_key[i]
            n, g = len(robot.arm_joint_indices), len(robot.gripper_joint_indices)
            groups.setdefault((str(arm.device), n, g), []).append((arm, robot))
    grip_memory = {}
    rm._vr_grip_memory = grip_memory
    buffers = {key: (np.empty((len(arms), 2*key[1]+key[2]),dtype=np.float32),
                     torch.empty((len(arms), 2*key[1]+key[2]),device=arms[0][0].device,dtype=torch.float32),
                     torch.tensor([0],device=arms[0][0].device,dtype=torch.int32))
               for key, arms in groups.items()}

    def control_robot(meta_control_list=None):
        if len(meta_control_list) != 1 or not isinstance(meta_control_list[0], MetaControl):
            raise ValueError("One MetaControl is required")
        meta = meta_control_list[0]
        resolved = getattr(meta, "_vr_resolved", None)
        if resolved is None:
            resolved = meta.get_action(rm, 0)
        for key, arms in groups.items():
            _, n, g = key
            cpu, target, ids = buffers[key]
            jaw_velocity = [None] * len(arms)
            for row, (arm, robot) in enumerate(arms):
                q = resolved[rm.process_name(robot.arm_name)]
                grip = resolved[rm.process_name(robot.gripper_name)]
                commanded = np.asarray(grip["position"], dtype=np.float64).reshape(g)
                indices = [int(index) for index in robot.gripper_joint_indices]
                current = arm.data.joint_pos[0, indices].detach().cpu().numpy().astype(np.float64)
                name = rm.process_name(robot.gripper_name)
                # Both jaws share one opening. The official limiter steps about
                # 9 mm into a block every physics step, and the jaws then swap.
                position, velocity, grip_memory[name] = paired_grip_command(
                    current, commanded, grip_memory.get(name))
                jaw_velocity[row] = np.asarray(velocity, dtype=np.float32)
                cpu[row,:n] = np.asarray(q["position"]).reshape(n)
                cpu[row,n:n+g] = np.asarray(position, dtype=np.float32)
                cpu[row,n+g:] = np.broadcast_to(q["velocity"],(n,))
            target.copy_(torch.from_numpy(cpu))
            for row, (arm, robot) in enumerate(arms):
                arm.set_joint_position_target(target[row:row+1, :n+g],
                    joint_ids=list(robot.arm_joint_indices) + list(robot.gripper_joint_indices), env_ids=ids)
                arm.set_joint_velocity_target(target[row:row+1, n+g:], joint_ids=robot.arm_joint_indices, env_ids=ids)
                grip_velocity_t = torch.as_tensor(jaw_velocity[row], device=arm.device, dtype=torch.float32).view(1, g)
                arm.set_joint_velocity_target(grip_velocity_t, joint_ids=list(robot.gripper_joint_indices), env_ids=ids)
    rm.control_robot = control_robot
