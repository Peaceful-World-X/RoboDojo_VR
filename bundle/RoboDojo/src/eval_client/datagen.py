"""Sim data generation: per-frame recorder and pluggable action sources.

This module is the data-generation counterpart of the eval client. It records
one frame per 25 Hz control step (the same cadence the eval loop samples
observations at) and writes episodes in the official RoboDojo sim HDF5 layout,
so that ``XPolicyLab/scripts/transform_lerobot_v21_format.py`` can convert them
unchanged.

Layout written by :class:`DatagenRecorder` (xspark v1.0, see
``XPolicyLab/utils/data_loader.py``)::

    state/left_arm_joint_states    (T, 6) float32
    state/left_ee_joint_states     (T, 1) float32   # normalised gripper
    state/right_arm_joint_states   (T, 6) float32
    state/right_ee_joint_states    (T, 1) float32
    action/<same four keys>        (T, 6)/(T, 1)     # action[t] = state[t+1]
    vision/<cam>/colors            (T,) encoded JPEG buffers
    instructions                   (1,) utf-8
    debug/commanded_joint_target   (T, 14) float32   # diagnostics only

``action`` follows the released episodes exactly: ``action[t] = state[t+1]`` for
every frame but the last, where ``action[T-1] = state[T-1]`` (the released data
repeats the final state rather than zero-padding). Writing the action group is
required by the lerobot converter; note the aloha converter
(``transform_aloha_hdf5_format.py``) expects a flat ``action`` dataset instead
and is therefore not applicable to these files.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# sim observation key -> HDF5 dataset name under `state/`
STATE_KEYS = (
    ("left_arm_joint_state", "state/left_arm_joint_states"),
    ("left_ee_joint_state", "state/left_ee_joint_states"),
    ("right_arm_joint_state", "state/right_arm_joint_states"),
    ("right_ee_joint_state", "state/right_ee_joint_states"),
)

# sim observation camera key -> HDF5 dataset name under `vision/`
DEFAULT_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

JPEG_QUALITY = 95


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor / list / ndarray to a detached numpy array."""
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _encode_jpeg(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    """JPEG-encode an RGB uint8 frame.

    cv2 is imported lazily: the encoder is the only cv2 dependency of the
    recorder and the module must import cleanly on hosts without it.
    """
    import cv2

    frame = np.ascontiguousarray(rgb)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"unexpected frame shape for JPEG encoding: {frame.shape}")
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


@dataclass
class EpisodeBuffer:
    """Per-env accumulation buffer for one episode."""

    env_idx: int
    layout_id: int
    task_name: str
    instruction: str = ""
    states: list = field(default_factory=list)
    frames: dict[str, list] = field(default_factory=dict)
    last_window: int = -1
    started_at: float = field(default_factory=time.time)
    # diagnostics: commanded joint target observed at each frame (optional)
    commanded: list = field(default_factory=list)

    def n_frames(self) -> int:
        return len(self.states)


class DatagenRecorder:
    """Record every observation that the eval loop samples into an episode file.

    The recorder deliberately hangs off ``get_obs_batch`` rather than off
    ``step``: in the eval loop (``XPolicyLab/policy/*/deploy.py``) observations
    are sampled exactly once per control step, i.e. every ``collect_interval``
    physics steps (0.04 s at ``dt=0.004`` and ``collect_freq=25``), which is the
    25 Hz frame rate the released dataset uses. Hooking the same call also
    reuses the render the observation path already performs, so recording adds
    only the JPEG encode.
    """

    def __init__(self, cfg: dict, env, default_out_dir: str):
        self.cfg = dict(cfg or {})
        self.env = env
        self.task_name = getattr(env, "task_name", "unknown")
        self.out_dir = self.cfg.get("out_dir") or default_out_dir
        self.cameras = tuple(self.cfg.get("cameras") or DEFAULT_CAMERAS)
        self.save_videos = bool(self.cfg.get("save_videos", False))
        self.save_commanded = bool(self.cfg.get("save_commanded", True))
        self.min_frames = int(self.cfg.get("min_frames", 30))
        self.jpeg_quality = int(self.cfg.get("jpeg_quality", JPEG_QUALITY))
        self.instructions = self.cfg.get("instructions")

        interval = getattr(env.obs_manager, "collect_interval", 0)
        self.interval = int(interval) if interval else 0
        self.fps = int(getattr(env.obs_manager, "collect_freq", 25) or 25)

        self.episodes: dict[int, EpisodeBuffer] = {}
        self.step_counters: dict[int, int] = {}
        self.committed: list[dict] = []
        self.rejected: list[dict] = []
        os.makedirs(self.out_dir, exist_ok=True)

    # ---------------------------------------------------------------- episode
    def begin_episode(self, env_idx: int, layout_id: int, instruction: str = ""):
        self.episodes[env_idx] = EpisodeBuffer(
            env_idx=env_idx,
            layout_id=int(layout_id),
            task_name=self.task_name,
            instruction=instruction,
            frames={cam: [] for cam in self.cameras},
        )
        self.step_counters[env_idx] = 0
        if self.instructions:
            self.episodes[env_idx].instruction = str(self.instructions)

    def abort_episode(self, env_idx: int):
        self.episodes.pop(env_idx, None)
        self.step_counters.pop(env_idx, None)

    def on_physics_step(self, env_idx_list):
        for env_idx in env_idx_list:
            if env_idx in self.step_counters:
                self.step_counters[env_idx] += 1

    def note_commanded(self, env_idx: int, action: dict):
        """Store the commanded joint target for the frame about to execute."""
        ep = self.episodes.get(env_idx)
        if ep is None or not self.save_commanded:
            return
        try:
            row = []
            for key, _ in STATE_KEYS:
                value = _as_numpy(action[key]).reshape(-1)[:1] if key.endswith("ee_joint_state") else _as_numpy(action[key]).reshape(-1)
                row.extend(np.asarray(value, dtype=np.float32).tolist())
            ep.commanded.append(row)
        except Exception:
            ep.commanded.append([])

    def capture_batch(self, data_list):
        """Capture the observations returned by one ``get_obs_batch`` call."""
        for obs in data_list:
            if not isinstance(obs, dict):
                continue
            env_idx = obs.get("env_idx")
            if env_idx is None or env_idx not in self.episodes:
                continue
            ep = self.episodes[env_idx]
            if not ep.instruction:
                # The observation carries the scene-grounded instruction that the
                # eval path feeds the policy (DescManager paraphrases); reusing it
                # keeps the training text in the same distribution as evaluation.
                instruction = obs.get("instruction")
                if isinstance(instruction, (list, tuple)):
                    instruction = next((str(s) for s in instruction if s), "")
                if instruction:
                    ep.instruction = str(instruction)
            window = self.step_counters.get(env_idx, 0) // self.interval if self.interval else ep.n_frames()
            if window == ep.last_window:
                continue
            ep.last_window = window
            state = obs.get("state") or {}
            try:
                row = np.concatenate(
                    [_as_numpy(state[key]).reshape(-1) for key, _ in STATE_KEYS]
                ).astype(np.float32)
            except KeyError as exc:
                print(f"[Datagen] env{env_idx} missing state key {exc}; frame dropped")
                continue
            ep.states.append(row)
            vision = obs.get("vision") or {}
            for cam in self.cameras:
                cam_data = vision.get(cam)
                color = cam_data.get("color") if isinstance(cam_data, dict) else None
                ep.frames[cam].append(None if color is None else _as_encode(color, self.jpeg_quality))
    # ---------------------------------------------------------------- finalize
    def _reject(self, record: dict, reason: str):
        """Record a rejected episode on disk.

        Rejections must be visible to the queue runner: an episode that fails the
        quality gate looks exactly like a crash otherwise (no HDF5, no meta line).
        """
        record["rejected"] = reason
        self.rejected.append(record)
        with open(os.path.join(self.out_dir, "rejected.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[Datagen] rejected layout={record.get('layout_id')} frames={record.get('frames')}: {reason}")

    def finalize_episode(self, env_idx: int, success: bool, score: float):
        ep = self.episodes.pop(env_idx, None)
        self.step_counters.pop(env_idx, None)
        if ep is None:
            return
        states = ep.states
        n = len(states)
        record = {
            "task": ep.task_name,
            "layout_id": ep.layout_id,
            "success": bool(success),
            "score": float(score),
            "frames": int(n),
            "fps": self.fps,
            "seconds": round(n / self.fps, 3) if self.fps else None,
            "cameras": list(self.cameras),
            "instruction": ep.instruction,
            "duration_s": round(time.time() - ep.started_at, 3),
        }
        if n < self.min_frames:
            self._reject(record, f"frames {n} < min_frames {self.min_frames}")
            return
        if not ep.instruction:
            # The learner is language-conditioned; an episode without the scene
            # instruction would silently teach an empty prompt.
            self._reject(record, "no instruction captured (obs carried none)")
            return
        try:
            path = self._write_hdf5(ep, states, success=bool(success))
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self._reject(record, f"hdf5 write failed: {exc}")
            return
        record["hdf5"] = os.path.relpath(path, self.out_dir)
        self.committed.append(record)
        with open(os.path.join(self.out_dir, "meta.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[Datagen] episode task={ep.task_name} layout={ep.layout_id} "
            f"frames={n} success={success} -> {path}"
        )

    def _write_hdf5(self, ep: EpisodeBuffer, states: list, success: bool = False) -> str:
        import h5py

        os.makedirs(self.out_dir, exist_ok=True)
        outcome = "success" if success else "fail"
        tag = f"{outcome}_{ep.layout_id:07d}" if ep.layout_id >= 0 else outcome
        out_path = os.path.join(self.out_dir, f"episode_{tag}_{int(time.time() * 1000) % 1000000:06d}.hdf5")
        tmp_path = out_path + ".tmp"
        arr = np.stack(states).astype(np.float32)  # (T, 14)
        # action[t] = state[t+1]; the released episodes repeat the last state
        # instead of zero-padding, so mirror that exactly.
        action_arr = np.concatenate([arr[1:], arr[-1:]], axis=0) if len(arr) > 1 else arr.copy()
        with h5py.File(tmp_path, "w") as handle:
            for group_name, source in (("state", arr), ("action", action_arr)):
                group = handle.create_group(group_name)
                offset = 0
                for key, dataset_name in STATE_KEYS:
                    dim = 6 if key.endswith("arm_joint_state") else 1
                    group.create_dataset(
                        dataset_name.split("/", 1)[1],
                        data=source[:, offset : offset + dim],
                        dtype=np.float32,
                    )
                    offset += dim
            vision_group = handle.create_group("vision")
            for cam in self.cameras:
                buffers = ep.frames.get(cam) or []
                encoded = [b if b is not None else b"" for b in buffers]
                max_len = max((len(b) for b in encoded), default=1) or 1
                dataset = np.array(encoded, dtype=f"S{max_len}")
                vision_group.create_group(cam).create_dataset("colors", data=dataset)
            if ep.instruction:
                handle.create_dataset(
                    "instructions",
                    data=np.asarray([ep.instruction], dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )
            if ep.commanded:
                handle.create_dataset(
                    "debug/commanded_joint_target", data=np.asarray(ep.commanded, dtype=np.float32)
                )
        os.replace(tmp_path, out_path)
        return out_path

    def record_expert_report(self, report: dict) -> None:
        """Persist the planner report of a scripted action source."""
        if not report:
            return
        with open(os.path.join(self.out_dir, "expert_plans.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        return {
            "task": self.task_name,
            "out_dir": self.out_dir,
            "fps": self.fps,
            "cameras": list(self.cameras),
            "committed": len(self.committed),
            "rejected": len(self.rejected),
            "committed_frames": int(sum(r["frames"] for r in self.committed)),
        }


def _as_encode(color, quality: int) -> bytes:
    """Encode one frame, tolerating torch tensors and float images."""
    return _encode_jpeg(_as_numpy(color), quality)


# --------------------------------------------------------------------- sources
class HoldActionSource:
    """Hold the current joint positions.

    No policy is involved: this exercises the full action path (validation →
    interpolation → control manager → physics) with a well-defined, repeatable
    motion, which is what the recorder and throughput benchmarks need.
    """

    name = "hold"

    def get_action(self, env, obs):
        state = obs["state"]
        action = {}
        for key, _ in STATE_KEYS:
            action[key] = np.asarray(_as_numpy(state[key]).reshape(-1), dtype=np.float32)
        return action


class ReplayActionSource:
    """Replay a 14-dim absolute joint-target trajectory.

    The trajectory uses the dataset convention: ``[L6, L_grip, R6, R_grip]``
    with joints in radians and grippers normalised to [0, 1]. One trajectory row
    corresponds to one control step, i.e. one recorded frame.
    """

    name = "replay"

    def __init__(self, trajectory: np.ndarray):
        traj = np.asarray(trajectory, dtype=np.float32)
        if traj.ndim != 2 or traj.shape[1] != 14:
            raise ValueError(f"replay trajectory must be (T, 14), got {traj.shape}")
        self.trajectory = traj
        self.idx = 0

    @classmethod
    def from_file(cls, path: str) -> "ReplayActionSource":
        if path.endswith(".npz"):
            with np.load(path) as data:
                key = "action" if "action" in data else list(data.keys())[0]
                return cls(data[key])
        if path.endswith(".npy"):
            return cls(np.load(path))
        raise ValueError(f"unsupported replay trajectory format: {path}")

    def on_episode_start(self, env, env_idx: int = 0):
        """Rewind for the next episode.

        Without this the index stays at the end of the trajectory, so every
        episode after the first replays one stale target and the frame floor
        then rejects it.
        """
        self.idx = 0

    def get_action(self, env, obs):
        row = self.trajectory[min(self.idx, len(self.trajectory) - 1)]
        self.idx += 1
        return {
            "left_arm_joint_state": row[0:6],
            "left_ee_joint_state": row[6:7],
            "right_arm_joint_state": row[7:13],
            "right_ee_joint_state": row[13:14],
        }

    def exhausted(self) -> bool:
        return self.idx >= len(self.trajectory)


class GripperActionSource:
    """Rule-based gripper script: arms hold, grippers follow a fixed schedule.

    This is the minimal end-to-end exercise of the scripted-action path: the
    arm joints track the observed state exactly like :class:`HoldActionSource`
    while the gripper dims follow a schedule of ``value:frames`` phases.
    Values live in the dataset's normalised gripper convention — for the X5
    (``sign=1``, ``scale=[-0.01, 0.044]``) ``1.0`` is fully open and ``0.0``
    fully closed; ``hold`` keeps the currently observed opening.

    Spec (comma-separated ``key=value`` items, like the expert spec; ``;``
    separates phases inside ``seq`` because the top level already uses ``,``)::

        side=both          # left | right | both — which gripper runs the script
        loop=0             # 1 repeats the schedule until step_lim
        seq=open:25;close:25;open:25;close:25   # value:frames phases
    """

    name = "gripper"

    DEFAULT_SEQ = "open:25;close:25;open:25;close:25"
    _WORDS = {"open": 1.0, "close": 0.0, "hold": None}

    def __init__(self, spec: str = ""):
        self.side = "both"
        self.loop = False
        seq_text = self.DEFAULT_SEQ
        for item in filter(None, (spec or "").split(",")):
            key, _, value = item.partition("=")
            key, value = key.strip(), value.strip()
            if not value:
                raise ValueError(f"gripper spec item {item!r} has no value")
            if key == "side":
                if value not in ("left", "right", "both"):
                    raise ValueError(f"gripper side must be left/right/both, got {value!r}")
                self.side = value
            elif key == "loop":
                self.loop = value.lower() in ("1", "true", "yes")
            elif key == "seq":
                seq_text = value
            else:
                raise ValueError(f"unknown gripper spec key {key!r} (side/loop/seq)")
        self.seq = self._parse_seq(seq_text)
        self.total = sum(frames for _, frames in self.seq)
        self.counters: dict[int, int] = {}

    @classmethod
    def _parse_seq(cls, text: str):
        seq = []
        for item in filter(None, text.split(";")):
            if ":" not in item:
                raise ValueError(f"gripper seq phase {item!r} must be value:frames")
            value_text, _, frames_text = item.partition(":")
            value_text = value_text.strip().lower()
            frames = int(frames_text)
            if frames < 1:
                raise ValueError(f"gripper seq phase {item!r} needs frames >= 1")
            if value_text in cls._WORDS:
                value = cls._WORDS[value_text]
            else:
                value = float(value_text)
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"gripper seq value {value_text!r} outside [0, 1]")
            seq.append((value, frames))
        if not seq:
            raise ValueError("gripper seq is empty")
        return seq

    def on_episode_start(self, env, env_idx: int = 0):
        # on_episode_start is invoked once per episode batch (env_idx=0), so a
        # full reset is the right rewind semantics for every env.
        self.counters.clear()

    def _scheduled(self, step: int):
        if self.loop:
            step = step % self.total
        for value, frames in self.seq:
            if step < frames:
                return value
            step -= frames
        return self.seq[-1][0]

    def get_action(self, env, obs):
        env_idx = obs.get("env_idx", 0)
        step = self.counters.get(env_idx, 0)
        self.counters[env_idx] = step + 1
        scheduled = self._scheduled(step)
        state = obs["state"]
        action = {}
        for key, _ in STATE_KEYS:
            current = np.asarray(_as_numpy(state[key]).reshape(-1), dtype=np.float32)
            if key.endswith("ee_joint_state") and scheduled is not None:
                side = key.split("_", 1)[0]
                if self.side in (side, "both"):
                    current = np.asarray([scheduled], dtype=np.float32)
            action[key] = current
        return action

    def exhausted(self) -> bool:
        if self.loop or not self.counters:
            return False
        return all(step >= self.total for step in self.counters.values())


class ExpertActionSource:
    """Drive an episode from a task expert's planned joint trajectory.

    The expert plans once per episode (it needs the scene: object poses and
    affordances), then this source replays the resulting (T, 14) trajectory
    exactly like :class:`ReplayActionSource`. This is the mechanism the Open-task
    experts use (docs/DATAGEN_PLAN.md P4): planning lives in the expert, the
    action plumbing is shared.
    """

    name = "expert"

    def __init__(self, spec: str = "reach:label=cube0,side=right"):
        self.spec = spec or "reach:label=cube0,side=right"
        self.trajectory = None
        self.idx = 0
        self.report: dict = {}

    def _build_expert(self):
        from src.eval_client.expert.probe import ReachProbeExpert

        kind, _, raw = self.spec.partition(":")
        kwargs = {}
        for item in filter(None, raw.split(",")):
            key, _, value = item.partition("=")
            kwargs[key.strip()] = value.strip()
        if kind in ("reach", "probe"):
            if "steps_per_segment" in kwargs:
                kwargs["steps_per_segment"] = int(kwargs["steps_per_segment"])
            if "pre_offset" in kwargs:
                kwargs["pre_offset"] = float(kwargs["pre_offset"])
            return ReachProbeExpert(**kwargs)
        raise ValueError(f"unknown datagen expert {kind!r} (available: reach)")

    def on_episode_start(self, env, env_idx: int = 0):
        """Called once per episode, after the scene has been built."""
        expert = self._build_expert()
        self.trajectory = expert.plan(env, env_idx=env_idx)
        self.report = dict(getattr(expert, "report", {}))
        self.idx = 0
        if env.datagen is not None:
            env.datagen.record_expert_report(self.report)
        print(f"[Datagen][expert] planned {self.trajectory.shape[0]} frames: {self.report}")

    def get_action(self, env, obs):
        row = self.trajectory[min(self.idx, len(self.trajectory) - 1)]
        self.idx += 1
        return {
            "left_arm_joint_state": row[0:6],
            "left_ee_joint_state": row[6:7],
            "right_arm_joint_state": row[7:13],
            "right_ee_joint_state": row[13:14],
        }

    def exhausted(self) -> bool:
        return self.trajectory is not None and self.idx >= len(self.trajectory)


def build_action_source(cfg: dict):
    """Build the action source described by the datagen config.

    Returns ``None`` for the default in-process policy path, in which case the
    regular ``XPolicyLab`` deploy module drives the episode.
    """
    kind = str((cfg or {}).get("action_source", "policy")).lower()
    if kind in ("policy", "server", "ws"):
        return None
    if kind == "hold":
        return HoldActionSource()
    if kind == "replay":
        path = cfg.get("replay_path")
        if not path:
            raise ValueError("datagen.action_source=replay requires datagen.replay_path")
        return ReplayActionSource.from_file(path)
    if kind == "gripper":
        return GripperActionSource(cfg.get("gripper_spec") or "")
    if kind == "expert":
        return ExpertActionSource(cfg.get("expert_spec") or "")
    raise ValueError(f"unknown datagen action_source: {kind}")
