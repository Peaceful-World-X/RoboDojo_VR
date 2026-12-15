"""Minimal expert that proves the affordance -> cuRobo -> recorded-episode chain.

It does not solve a task: it picks a labelled object, composes its grasp poses
from the shipped affordances, plans to them with cuRobo and emits the
concatenated joint trajectory. Running it through the datagen path shows that a
scripted (policy-free) action source can produce valid episodes, which is the
mechanism the Open-task experts will use.
"""

from __future__ import annotations

import time

import numpy as np

from src.eval_client.expert import base


class ReachProbeExpert:
    """Plan to a pre-grasp and a grasp pose of one labelled object."""

    def __init__(self, label: str = "cube0", side: str = "right", steps_per_segment: int = 40, pre_offset: float = 0.08):
        self.label = label
        self.side = side
        self.steps_per_segment = steps_per_segment
        self.pre_offset = pre_offset
        self.report: dict = {}

    def plan(self, env, env_idx: int = 0):
        """Return a (T, 14) absolute joint-target trajectory for both arms."""
        t0 = time.time()
        robot = base.arm_robot(env, self.side)
        other = base.arm_robot(env, "right" if self.side == "left" else "left")

        metadata = self._metadata_for(env, env_idx, self.label)
        tag = base.choose_place_tag(metadata)
        frame = base.affordance_frame(metadata, tag, circle="contact_circle") if tag else None
        if frame is None:
            raise RuntimeError(f"{self.label}: no usable active.place affordance (tag={tag})")

        obj_pos, obj_quat = base.instance_pose_world(env, self.label, env_idx)
        grasp = base.compose_world_pose(obj_pos, obj_quat, frame)
        pre_grasp = base.offset_pose(grasp, dz=self.pre_offset)
        retreat = base.offset_pose(grasp, dz=self.pre_offset * 1.5)

        self.report = {
            "label": self.label,
            "side": self.side,
            "place_tag": tag,
            "object_pos": [round(float(v), 4) for v in obj_pos],
            "grasp_pos": [round(float(v), 4) for v in grasp[:3]],
            "grasp_quat": [round(float(v), 4) for v in grasp[3:]],
            "segments": [],
        }

        current = base.current_joints(env, robot, env_idx)
        segments = []
        for name, pose in (("pre_grasp", pre_grasp), ("grasp", grasp), ("retreat", retreat)):
            started = time.time()
            result = base.plan_to_pose(env, robot, pose, env_idx=env_idx, curr_joint=current)
            elapsed = round(time.time() - started, 2)
            entry = {"segment": name, "status": result.get("status"), "seconds": elapsed}
            if result.get("status") != "Success":
                entry["note"] = "no plan; keeping the current pose for this segment"
                self.report["segments"].append(entry)
                continue
            path = np.asarray(result["position"], dtype=float)
            entry["waypoints"] = int(path.shape[0])
            self.report["segments"].append(entry)
            current = path[-1]
            segments.append(base.resample_joint_path(path, self.steps_per_segment))

        if not segments:
            raise RuntimeError(f"{self.label}: cuRobo failed to plan any segment")

        joints = np.concatenate(segments, axis=0)
        other_joints = np.repeat(base.current_joints(env, other, env_idx)[None, :], joints.shape[0], axis=0)
        gripper_side = np.full((joints.shape[0], 1), base.gripper_normalised(env, robot, env_idx))
        gripper_other = np.full((joints.shape[0], 1), base.gripper_normalised(env, other, env_idx))

        left, right = (joints, other_joints) if self.side == "left" else (other_joints, joints)
        left_grip, right_grip = (gripper_side, gripper_other) if self.side == "left" else (
            gripper_other,
            gripper_side,
        )
        trajectory = np.concatenate([left, left_grip, right, right_grip], axis=1).astype(np.float32)
        self.report["frames"] = int(trajectory.shape[0])
        self.report["plan_seconds"] = round(time.time() - t0, 2)
        return trajectory

    def available_labels(self, env, env_idx: int = 0) -> list:
        layout_manager = env.scene_manager.layout_manager
        labels = []
        for section in ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid"):
            for record in layout_manager.object_records_by_type[section].layout_records_by_env[env_idx]:
                label = record.get("label")
                if label:
                    labels.append(f"{label}({section}/{record.get('category')})")
        return labels

    def _metadata_for(self, env, env_idx: int, label: str) -> dict:
        layout_manager = env.scene_manager.layout_manager
        for section in ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid"):
            for record in layout_manager.object_records_by_type[section].layout_records_by_env[env_idx]:
                if record.get("label") != label:
                    continue
                metadata = base.load_object_metadata(
                    section,
                    record["category"],
                    int(record.get("category_idx", 0)),
                    is_cluttered=record.get("type") == "cluttered",
                )
                if metadata:
                    return metadata
        raise KeyError(f"{label!r} not found in this scene; available labels: {self.available_labels(env, env_idx)}")
