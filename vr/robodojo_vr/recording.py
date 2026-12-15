"""Episode transactions and raw teleop metadata, reusing the official layout."""

import copy
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from src.eval_client.datagen import DatagenRecorder, STATE_KEYS, _encode_jpeg
from .index_lock import index_lock
from .writer import RecordingWorker

JPEG_WRITE_BATCH_BYTES = 8 * 1024 * 1024


def write_jpeg_dataset(group, buffers):
    """Keep the official fixed-byte format without copying a whole episode."""
    width = max((len(value) for value in buffers if value is not None), default=1) or 1
    batch = max(1, JPEG_WRITE_BATCH_BYTES // width)
    dataset = group.create_dataset("colors", shape=(len(buffers),), dtype=f"S{width}")
    for start in range(0, len(buffers), batch):
        rows = [value if value is not None else b"" for value in buffers[start:start+batch]]
        dataset[start:start+len(rows)] = np.asarray(rows, dtype=f"S{width}")


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(plain(value), handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_index(path, record):
    """Replace the complete index so a failed append cannot leave half a row."""
    path = Path(path)
    with index_lock(path.parent):
        previous = path.read_text(encoding="utf-8") if path.exists() else ""
        rows = [json.loads(line) for line in previous.splitlines() if line.strip()]
        if any(row["episode_id"] == record["episode_id"] for row in rows):
            sync_directory(path.parent)
            return
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(previous)
            if previous and not previous.endswith("\n"):
                handle.write("\n")
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)


class TeleopRecorder(DatagenRecorder):
    def __init__(self, cfg, env, out_dir, scene_key, calibration, purpose):
        super().__init__(cfg, env, out_dir)
        self.scene_key, self.calibration, self.purpose = scene_key, calibration, purpose
        self.context = {}
        self.raw_frames = []
        self.events = []
        self.episode_id = None
        self.save_error = None
        self.last_result = None
        self.worker = None
        if cfg.get("recording_mode", "sync") == "async":
            self.worker = RecordingWorker(self._consume, int(cfg.get("recording_queue_frames", 32)))
            env.datagen_skip_video = True

    def _consume(self, job):
        ep, index, images = job
        for cam, image in images.items():
            ep.frames[cam][index] = _encode_jpeg(image, self.jpeg_quality)
        if self.save_videos:
            # This method only feeds owned RGB arrays to ffmpeg; no scene APIs.
            self.env._stream_vision(0, {"vision": {cam: {"color": image} for cam, image in images.items()}})

    def drain(self):
        if self.worker:
            self.worker.drain()

    def close_worker(self):
        if self.worker:
            try:
                self.worker.drain(timeout=5)
            except Exception:
                self.env._abort_video_writers([0])
            self.worker.close()

    def begin_episode(self, env_idx, layout_id, instruction=""):
        super().begin_episode(env_idx, layout_id, instruction)
        self.raw_frames, self.events = [], []
        self.save_error = self.last_result = None

    def event(self, kind, **values):
        self.events.append({"event": kind, "monotonic_ns": time.monotonic_ns(), **plain(values)})

    def capture_batch(self, data_list):
        ep = self.episodes.get(0)
        before = len(ep.states) if ep else 0
        super().capture_batch([{**obs, "vision": {}} for obs in data_list] if self.worker else data_list)
        after = len(ep.states) if ep else 0
        if after > before:
            item = plain(self.context)
            item["observation_monotonic_ns"] = time.monotonic_ns()
            item["frame_index"] = after - 1
            self.raw_frames.append(item)
            if self.worker:
                vision = data_list[0].get("vision", {})
                images = {}
                for cam in self.cameras:
                    value = vision[cam]["color"]
                    owned = data_list[0].get("_owned_vision") and value.flags.owndata and value.flags.c_contiguous
                    images[cam] = value if owned else np.array(value,copy=True,order="C")
                self.worker.submit((ep, after-1, images))

    def action_completed(self, sequence, started_ns, completed_ns, sim_time_s):
        # Both the pre-action observation and an automatically sampled terminal
        # observation can belong to this action. Keep their actual sample clocks.
        for row in reversed(self.raw_frames):
            if row.get("control_started_monotonic_ns") != started_ns:
                break
            row.update(applied_sequence=sequence, action_completed_monotonic_ns=completed_ns,
                       sim_time_after_action_s=sim_time_s)

    def _write_hdf5(self, ep, states, success=False):
        import h5py
        # The upstream writer pads every JPEG in an episode into one large
        # array. A long, noisy recording can need several additional GB while
        # saving. Preserve its schema, but serialize JPEGs in bounded batches.
        directory = Path(self.out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        outcome = "success" if success else "fail"
        tag = f"{outcome}_{ep.layout_id:07d}" if ep.layout_id >= 0 else outcome
        path = directory / f"episode_{tag}_{int(time.time()*1000)%1000000:06d}.hdf5"
        temporary = path.with_suffix(path.suffix+".tmp")
        values = np.stack(states).astype(np.float32)
        actions = np.concatenate([values[1:], values[-1:]], axis=0) if len(values)>1 else values.copy()
        with h5py.File(temporary, "w") as handle:
            for name, rows in (("state", values), ("action", actions)):
                group = handle.create_group(name)
                offset = 0
                for key, dataset_name in STATE_KEYS:
                    width = 6 if key.endswith("arm_joint_state") else 1
                    group.create_dataset(dataset_name.split("/",1)[1], data=rows[:,offset:offset+width], dtype=np.float32)
                    offset += width
            vision = handle.create_group("vision")
            for camera in self.cameras:
                write_jpeg_dataset(vision.create_group(camera), ep.frames.get(camera) or [])
            if ep.instruction:
                handle.create_dataset("instructions", data=np.asarray([ep.instruction],dtype=object),
                                      dtype=h5py.string_dtype("utf-8"))
            if ep.commanded:
                handle.create_dataset("debug/commanded_joint_target", data=np.asarray(ep.commanded,dtype=np.float32))
        os.replace(temporary, path)
        with h5py.File(path, "a") as handle:
            group = handle.require_group("debug/vr")
            group.create_dataset("frames_json", data=np.asarray(
                [json.dumps(plain(row), ensure_ascii=False, allow_nan=False) for row in self.raw_frames], dtype=object),
                dtype=h5py.string_dtype("utf-8"))
            group.create_dataset("events_json", data=np.asarray(
                [json.dumps(plain(row), ensure_ascii=False, allow_nan=False) for row in self.events], dtype=object),
                dtype=h5py.string_dtype("utf-8"))
            handle.attrs["episode_id"] = self.episode_id
            handle.attrs["calibration_id"] = self.calibration["calibration_id"]
            handle.attrs["scene_key_json"] = json.dumps(self.scene_key, ensure_ascii=False)
            # A terminal observation has no subsequent command. Repeat the last
            # issued command for diagnostics, matching the state/action convention.
            rows = list(ep.commanded)
            if rows:
                rows.extend([rows[-1]] * (len(states) - len(rows)))
                del handle["debug/commanded_joint_target"]
                handle.create_dataset("debug/commanded_joint_target", data=np.asarray(rows[:len(states)], dtype=np.float32))
        with open(path, "rb") as handle:
            os.fsync(handle.fileno())
        return path

    def save(self, *, official_success, official_score, human_accept, reason, interrupted=False):
        ep = self.episodes.get(0)
        if ep is None or not ep.states:
            return {"saved": False, "reason": "empty_episode"}
        root = Path(self.out_dir)
        stage = root / ".pending" / self.episode_id
        final = root / "episodes" / self.episode_id
        stage.mkdir(parents=True, exist_ok=True)
        final.parent.mkdir(parents=True, exist_ok=True)
        frames = len(ep.states)
        try:
            self.drain()
            if not interrupted and frames < self.min_frames:
                raise ValueError(f"frames {frames} < min_frames {self.min_frames}")
            if not ep.instruction:
                raise ValueError("No scene instruction captured")
            if len(self.raw_frames) != frames:
                raise ValueError("Raw VR metadata and state frame counts differ")
            if not np.isfinite(np.asarray(ep.states)).all():
                raise ValueError("Nonfinite state")
            for cam in self.cameras:
                if len(ep.frames.get(cam, [])) != frames or any(not b for b in ep.frames[cam]):
                    raise ValueError(f"Missing camera frames: {cam}")
            if final.exists():
                record = json.loads((final / "metadata.json").read_text())
                interrupted = bool(record["interrupted"])
            else:
                original_out = self.out_dir
                self.out_dir = str(stage)
                try:
                    hdf5 = Path(self._write_hdf5(ep, ep.states, success=official_success))
                finally:
                    self.out_dir = original_out
                videos = {}
                if self.save_videos:
                    writers = self.env.video_writers.get(0, {})
                    for cam in self.cameras:
                        path = stage / f"{cam}.mp4"
                        writer = writers.get(cam)
                        if writer is not None:
                            writer.close(announce=False)
                            if writer.n_frames != frames:
                                raise ValueError(f"Video/state frame mismatch: {cam}")
                            os.replace(writer.out_path, path)
                            writers.pop(cam)
                        elif not path.is_file():
                            raise ValueError(f"Missing video writer: {cam}")
                        if path.stat().st_size == 0:
                            raise ValueError(f"Empty video: {cam}")
                        with path.open("rb") as handle:
                            os.fsync(handle.fileno())
                        videos[cam] = str(path.relative_to(stage))
                record = {"episode_id": self.episode_id, "task": ep.task_name,
                          "layout_id": ep.layout_id, "scene_key": self.scene_key,
                          "success": bool(official_success), "score": float(official_score),
                          "human_accept": bool(human_accept), "interrupted": interrupted,
                          "purpose": "diagnostic" if interrupted else self.purpose,
                          "training_eligible": self.purpose == "training" and human_accept and official_success and not interrupted
                              and self.context.get("input", {}).get("source") == "real",
                          "format_valid": True, "task_quality_pass": None,
                          "physical_pass": None, "end_reason": reason,
                          "frames": frames, "fps": self.fps, "cameras": list(self.cameras),
                          "instruction": ep.instruction, "calibration": self.calibration,
                          "source": self.context.get("input", {}).get("source", "unknown"),
                          "duration_s": time.time() - ep.started_at,
                          "hdf5": str(hdf5.relative_to(stage)), "videos": videos,
                          "version": "robodojo-vr-dev-0.1.0"}
                durable_json(stage / "metadata.json", record)
                sync_directory(stage)
                os.replace(stage, final)
                sync_directory(final.parent)
            indexed = {r["episode_id"] for r in self.committed}
            if self.episode_id not in indexed:
                index_record = {**record, "hdf5": str((final / record["hdf5"]).relative_to(root)),
                                "videos": {cam: str((final / path).relative_to(root))
                                           for cam, path in record["videos"].items()}}
                index = root / ("interrupted.jsonl" if interrupted else "meta.jsonl")
                commit_index(index, index_record)
                self.committed.append(index_record)
            if stage.exists():
                shutil.rmtree(stage)
            self.episodes.pop(0, None)
            self.step_counters.pop(0, None)
            self.env.video_writers.pop(0, None)
            self.last_result = {"saved": True, "episode_id": self.episode_id,
                                "frames": frames, "directory": str(final), "interrupted": interrupted}
            self.save_error = None
            return self.last_result
        except Exception as exc:
            self.save_error = f"{type(exc).__name__}: {exc}"
            durable_json(stage / "save-failure.json", {"episode_id": self.episode_id,
                         "error": self.save_error, "frames": frames, "saved": False})
            return {"saved": False, "reason": self.save_error, "recoverable_directory": str(stage)}

    def discard(self, reason):
        try:
            self.drain()
        except Exception:
            self.env._abort_video_writers([0])
        frames = len(self.episodes[0].states) if 0 in self.episodes else 0
        self.event("discard", reason=reason, frames=frames)
        durable_json(Path(self.out_dir) / "discarded" / f"{self.episode_id}.json",
                     {"episode_id": self.episode_id, "scene_key": self.scene_key,
                      "frames": frames, "reason": reason, "events": self.events})
        self.abort_episode(0)
        self.env._abort_video_writers([0])
        return {"discarded": True, "frames": frames}
