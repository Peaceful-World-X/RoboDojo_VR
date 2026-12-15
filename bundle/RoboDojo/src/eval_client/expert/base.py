"""Affordance-driven expert primitives for data generation (DATAGEN_PLAN P4-c).

This is the base layer the Open-task experts are built on: it turns the
per-object affordances shipped in the asset ``metadata.json`` into world-frame
grasp poses and plans motion to them with the existing cuRobo wrapper.

Affordance convention (taken from the repo's own consumer,
``env/reward_manager/func_parser.py:531-537``)::

    center  = metadata["active"]["place"][tag]["contact_circle"]["center"]
    pos_w   = object_pos + R(object_quat) @ center[:3]
    quat_w  = object_quat * center[3:]          # local grasp frame -> world

``projection_circle`` is the same frame used for placement checks, so a place
target can be composed the same way against a passive ``functional`` frame.

Nothing here is task specific; ``expert/probe.py`` is a minimal consumer used to
verify the whole chain (affordance -> pose -> cuRobo -> replanned joint
trajectory -> recorded episode) before the per-task experts are written.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from functools import lru_cache

import numpy as np

from env.global_configs import OBJECTS_PATH
from utils.transformer import matrix_to_pose, pose_to_matrix, quat_mul_wxyz

# `place` tags ordered by how easy they are to grasp from the robot's side.
GRASP_TAG_PREFERENCE = ("up", "straight_front", "side", "straight_back", "down")


@lru_cache(maxsize=2048)
def load_object_metadata(section: str, category: str, category_idx: int, is_cluttered: bool = False):
    """Read one asset's metadata.json (cached); roots are tried in order."""
    for bucket in ("Clutter", section) if is_cluttered else (section, "Clutter"):
        path = os.path.join(OBJECTS_PATH, bucket, category, f"{category_idx:05d}", "metadata.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
    return {}


def choose_place_tag(metadata: dict, preferred: str | None = None) -> str | None:
    """Pick a usable ``active.place`` tag, preferring a top-down approach."""
    place = (metadata.get("active") or {}).get("place") or {}
    if preferred:
        return preferred if preferred in place else None
    for tag in GRASP_TAG_PREFERENCE:
        if tag in place:
            return tag
    return next(iter(place), None)


def instance_pose_world(env, label: str, env_idx: int = 0):
    """World pose (pos(3,), quat wxyz(4,)) of the instance carrying ``label``."""
    layout_manager = env.scene_manager.layout_manager
    pos, rot = layout_manager.get_instance_pose(env_idx=env_idx, label=label, relative=False)
    if pos is None:
        raise KeyError(f"no instance with label {label!r} in env {env_idx}")
    pos = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, dtype=float).reshape(-1)[:3]
    rot = np.asarray(rot.detach().cpu() if hasattr(rot, "detach") else rot, dtype=float).reshape(-1)[:4]
    return pos, rot


def affordance_frame(metadata: dict, tag: str, circle: str = "contact_circle"):
    """Local grasp/place frame for ``tag`` as a 7-pose, or None."""
    data = ((metadata.get("active") or {}).get("place") or {}).get(tag)
    if not data:
        return None
    center = (data.get(circle) or {}).get("center")
    if center is None:
        return None
    return np.asarray(center, dtype=float).reshape(-1)[:7]


def compose_world_pose(object_pos, object_quat, local_pose) -> np.ndarray:
    """Compose an object's world pose with a local frame (see module docstring)."""
    world = pose_to_matrix(np.concatenate([np.asarray(object_pos)[:3], np.asarray(object_quat)[:4]])) @ pose_to_matrix(
        np.asarray(local_pose)[:7]
    )
    return matrix_to_pose(world)


def offset_pose(pose, dz: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Translate a 7-pose along its own axes."""
    matrix = pose_to_matrix(np.asarray(pose)[:7])
    matrix[:3, 3] += matrix[:3, :3] @ np.array([dx, dy, dz], dtype=float)
    return matrix_to_pose(matrix)


def twist_about_axis(pose, angle_rad: float, axis=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Rotate a 7-pose about its own ``axis`` (used for pouring/insertion motions)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    half = angle_rad / 2.0
    twist = np.array([np.cos(half), *(axis * np.sin(half))])
    matrix = pose_to_matrix(np.asarray(pose)[:7])
    rotation = pose_to_matrix(np.concatenate([[0, 0, 0], twist]))[:3, :3]
    out = np.eye(4)
    out[:3, :3] = matrix[:3, :3] @ rotation
    out[:3, 3] = matrix[:3, 3]
    return matrix_to_pose(out)


def arm_robot(env, side: str = "left"):
    """Robot handle for one arm; ``side`` in {left, right}."""
    for robot in env.robot_manager.robot_list:
        if robot.type == "target" and robot.arm_name == f"{side}_arm":
            return robot
    raise KeyError(f"no target arm named {side}_arm")


def planner_for(env, robot):
    return env.robot_manager.planner[robot.robot_name]


def current_joints(env, robot, env_idx: int = 0):
    return np.asarray(env.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx], dtype=float).reshape(-1)


def plan_to_pose(env, robot, target_pose_world, env_idx: int = 0, curr_joint=None):
    """Plan from the current joint state to a world EE pose.

    Returns ``{"status": "Success"/"Fail", "position": (n,6), "velocity": ...}``
    exactly as ``planner.plan_path`` does; "Fail" is a normal outcome (the
    caller decides whether to retry with another affordance tag or offset).
    """
    planner = planner_for(env, robot)
    joint = current_joints(env, robot, env_idx) if curr_joint is None else np.asarray(curr_joint).reshape(-1)
    return planner.plan_path(
        curr_joint_pos=joint,
        target_ee_pose=list(np.asarray(target_pose_world, dtype=float).reshape(-1)[:7]),
        real_robot_pose=deepcopy(robot.entity_origin_pose),
    )


def resample_joint_path(path, steps: int) -> np.ndarray:
    """Linearly resample a planned joint path to ``steps`` control points."""
    path = np.asarray(path, dtype=float)
    if path.shape[0] == 0:
        raise ValueError("empty joint path")
    if path.shape[0] == 1 or steps <= 1:
        return np.repeat(path[:1], max(steps, 1), axis=0)
    src = np.linspace(0.0, 1.0, path.shape[0])
    dst = np.linspace(0.0, 1.0, steps)
    return np.stack([np.interp(dst, src, path[:, dim]) for dim in range(path.shape[1])], axis=1)


def gripper_normalised(env, robot, env_idx: int = 0) -> float:
    """Current gripper opening in the [0, 1] convention used by the dataset."""
    value = env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]
    val = float(np.asarray(value).reshape(-1)[0])
    scale = robot.gripper_scale
    span = (scale[1] - scale[0]) or 1.0
    if robot.gripper_move["sign"] == 1:
        return float(np.clip((val - scale[0]) / span, 0.0, 1.0))
    return float(np.clip((scale[1] - val) / span, 0.0, 1.0))
