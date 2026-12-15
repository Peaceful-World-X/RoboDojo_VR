import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "bundle/RoboDojo")]
from robodojo_vr.recording import TeleopRecorder


class Writer:
    def __init__(self, path, frames=3, fail=False):
        self.out_path, self.n_frames, self.fail = str(path), frames, fail
        path.write_bytes(b"test video")
    def close(self, **_):
        if self.fail:
            raise OSError("encoder failure")


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = SimpleNamespace(task_name="stack_bowls", obs_manager=SimpleNamespace(collect_interval=10, collect_freq=25),
                                   video_writers={}, _abort_video_writers=lambda *_: None)
        self.rec = TeleopRecorder({"save_videos": True, "min_frames": 3}, self.env, str(self.root),
                                  {"layout_id": 0, "layout_sha256": "abc"},
                                  {"calibration_id": "test"}, "diagnostic")
        self.rec.begin_episode(0, 0, "Stack the three bowls together.")
        self.rec.episode_id = "episode-test"
        ep = self.rec.episodes[0]
        ep.states = [np.full(14, i, dtype=np.float32) for i in range(3)]
        ep.commanded = [np.zeros(14).tolist(), np.ones(14).tolist()]
        ep.frames = {cam: [b"JPEG"] * 3 for cam in self.rec.cameras}
        self.rec.raw_frames = [{"frame_index": i} for i in range(3)]
        self.env.video_writers[0] = {cam: Writer(self.root / (cam + ".tmp.mp4")) for cam in self.rec.cameras}

    def tearDown(self):
        self.temp.cleanup()

    def save(self, **kwargs):
        return self.rec.save(official_success=False, official_score=.15, human_accept=True,
                             reason="operator_finish", **kwargs)

    def test_atomic_save_and_official_labels_action_shift_terminal_command(self):
        import h5py
        result = self.save()
        self.assertTrue(result["saved"])
        lines = (self.root / "meta.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertFalse(record["success"])
        self.assertTrue(record["human_accept"])
        self.assertEqual(record["score"], .15)
        self.assertIsNone(record["physical_pass"])
        with h5py.File(self.root / record["hdf5"]) as handle:
            self.assertEqual(handle["state/left_arm_joint_states"].shape, (3, 6))
            np.testing.assert_array_equal(handle["action/left_arm_joint_states"][:], [[1]*6,[2]*6,[2]*6])
            self.assertEqual(handle["debug/commanded_joint_target"].shape, (3, 14))
            self.assertEqual(handle["debug/vr/frames_json"].shape, (3,))
        self.assertEqual(len(record["videos"]), 3)
        self.assertFalse((self.root / ".pending/episode-test").exists())

    def test_jpeg_save_bounds_temporary_memory_and_preserves_binary_schema(self):
        from robodojo_vr import recording
        import h5py
        camera = self.rec.cameras[0]
        expected = [bytes([i+1])*50 for i in range(3)]
        self.rec.episodes[0].frames[camera] = expected
        original = recording.np.asarray
        jpeg_batches = []
        def arrays(value, *args, **kwargs):
            result = original(value, *args, **kwargs)
            if result.dtype.kind == "S":
                jpeg_batches.append(result.nbytes)
            return result
        with mock.patch.object(recording, "JPEG_WRITE_BATCH_BYTES", 64), mock.patch.object(recording.np, "asarray", side_effect=arrays):
            result = self.save()
        self.assertTrue(result["saved"])
        self.assertTrue(jpeg_batches)
        self.assertLessEqual(max(jpeg_batches), 64)
        path = next((self.root/"episodes/episode-test").glob("*.hdf5"))
        with h5py.File(path) as handle:
            dataset = handle[f"vision/{camera}/colors"]
            self.assertEqual(dataset.dtype, np.dtype("S50"))
            self.assertEqual(list(dataset[:]), expected)

    def test_encoder_failure_never_acknowledges_save(self):
        self.env.video_writers[0][self.rec.cameras[1]].fail = True
        result = self.save()
        self.assertFalse(result["saved"])
        self.assertEqual(len(self.rec.committed), 0)
        self.assertFalse((self.root / "meta.jsonl").exists())
        self.assertIn(0, self.rec.episodes)
        self.assertTrue((self.root / ".pending/episode-test/save-failure.json").is_file())
        self.env.video_writers[0][self.rec.cameras[1]].fail = False
        self.assertTrue(self.save()["saved"])

    def test_short_or_missing_camera_not_committed(self):
        self.rec.min_frames = 4
        self.assertFalse(self.save()["saved"])
        self.rec.min_frames = 3
        self.rec.episodes[0].frames[self.rec.cameras[0]][0] = None
        self.assertFalse(self.save()["saved"])
        self.assertFalse((self.root / "meta.jsonl").exists())

    def test_disk_error_preserves_buffer_for_retry(self):
        with mock.patch.object(self.rec, "_write_hdf5", side_effect=OSError("disk full")):
            self.assertFalse(self.save()["saved"])
        self.assertIn(0, self.rec.episodes)
        self.assertTrue(self.save()["saved"])

    def test_index_commit_failure_can_retry_without_duplicate_or_partial_row(self):
        from robodojo_vr import recording
        original = recording.os.replace
        def replace(source, destination):
            if Path(destination).name == "meta.jsonl":
                raise OSError("index commit failure")
            return original(source, destination)
        with mock.patch.object(recording.os, "replace", side_effect=replace):
            self.assertFalse(self.save()["saved"])
        self.assertFalse((self.root / "meta.jsonl").exists())
        self.assertTrue((self.root / "episodes/episode-test/metadata.json").exists())
        self.assertTrue(self.save()["saved"])
        rows = (self.root / "meta.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0])["episode_id"], "episode-test")
        self.assertFalse((self.root / ".pending/episode-test").exists())

    def test_interrupted_episode_separate_from_training_index(self):
        self.rec.min_frames = 99
        self.assertTrue(self.save(interrupted=True)["saved"])
        self.assertFalse((self.root / "meta.jsonl").exists())
        record = json.loads((self.root / "interrupted.jsonl").read_text())
        self.assertTrue(record["interrupted"])
        self.assertFalse(record["training_eligible"])
        self.assertFalse(record["success"])

    def test_async_capture_owns_images_and_aligns_video_jpeg_states(self):
        self.env.obs_manager.collect_interval = 1
        self.env._stream_vision = lambda env_idx, frame: None
        rec = TeleopRecorder({"save_videos": False, "min_frames": 2, "recording_mode": "async"}, self.env,
                             str(self.root), {}, {"calibration_id": "test"}, "diagnostic")
        rec.begin_episode(0,0,"Test task")
        rec.episode_id = "async"
        colors = {cam: np.full((4,4,3),50,dtype=np.uint8) for cam in rec.cameras}
        from src.eval_client.datagen import STATE_KEYS
        observation = {"env_idx":0,"instruction":"Test task",
                       "state":{name:np.zeros(6 if "arm" in name else 1) for name,_ in STATE_KEYS},
                       "vision":{cam:{"color":value} for cam,value in colors.items()}}
        try:
            rec.context={"input":{"source":"mock"}}
            rec.capture_batch([observation])
            for value in colors.values():
                value[:] = 200
            rec.on_physics_step([0])
            rec.capture_batch([observation])
            rec.drain()
            import cv2
            for cam in rec.cameras:
                first = cv2.imdecode(np.frombuffer(rec.episodes[0].frames[cam][0],dtype=np.uint8),cv2.IMREAD_COLOR)
                second = cv2.imdecode(np.frombuffer(rec.episodes[0].frames[cam][1],dtype=np.uint8),cv2.IMREAD_COLOR)
                self.assertLess(float(first.mean()),100)
                self.assertGreater(float(second.mean()),100)
            self.assertTrue(rec.save(official_success=False,official_score=0,human_accept=True,reason="test")["saved"])
        finally:
            rec.close_worker()


if __name__ == "__main__":
    unittest.main()
