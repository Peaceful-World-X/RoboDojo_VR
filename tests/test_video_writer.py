from pathlib import Path
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle/RoboDojo"))
from utils.save_file import VideoStreamWriter


_FAKE_FFMPEG = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
import time

mode = os.environ.get("VIDEO_WRITER_FAKE_MODE", "normal")
if mode == "no_read":
    time.sleep(60)
elif mode == "no_exit":
    sys.stdin.buffer.read()
    time.sleep(60)
elif mode == "failure":
    sys.stdin.buffer.read()
    raise SystemExit(17)
else:
    sys.stdin.buffer.read()
    Path(sys.argv[-1]).write_bytes(b"fake encoded video")
'''


class VideoStreamWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.fake_ffmpeg = self.bin_dir / "ffmpeg"
        self.fake_ffmpeg.write_text(_FAKE_FFMPEG)
        self.fake_ffmpeg.chmod(self.fake_ffmpeg.stat().st_mode | stat.S_IXUSR)
        self.env = mock.patch.dict(
            os.environ,
            {
                "PATH": str(self.bin_dir) + os.pathsep + os.environ.get("PATH", ""),
                "VIDEO_WRITER_FAKE_MODE": "normal",
            },
            clear=False,
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def make_writer(self, name="video.mp4", **kwargs):
        height = kwargs.pop("height", 2)
        width = kwargs.pop("width", 2)
        options = {
            "fps": 5,
            "write_timeout": 0.2,
            "close_timeout": 0.2,
            "abort_timeout": 0.5,
        }
        options.update(kwargs)
        return VideoStreamWriter(
            str(self.root / name),
            height=height,
            width=width,
            channels=3,
            **options,
        )

    @staticmethod
    def frame():
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def assert_process_gone(self, proc):
        self.assertIsNotNone(proc)
        self.assertIsNotNone(proc.poll(), "controlled ffmpeg process is still running")
        with self.assertRaises(ProcessLookupError):
            os.kill(proc.pid, 0)

    def test_normal_frame_is_encoded_and_close_is_bounded(self):
        path = self.root / "normal.mp4"
        writer = self.make_writer("normal.mp4")
        proc = writer.proc
        writer.append(self.frame())
        self.assertEqual(writer.n_frames, 1)

        started = time.monotonic()
        writer.close(announce=False)
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 1.0)
        self.assertEqual(writer.n_frames, 1)
        self.assertIsNone(writer.proc)
        self.assertEqual(path.read_bytes(), b"fake encoded video")
        self.assert_process_gone(proc)

    def test_encoder_failure_raises_and_cannot_report_frames(self):
        os.environ["VIDEO_WRITER_FAKE_MODE"] = "failure"
        writer = self.make_writer("failure.mp4")
        proc = writer.proc
        writer.append(self.frame())

        with self.assertRaisesRegex(OSError, "ffmpeg failed"):
            writer.close(announce=False)

        self.assertEqual(writer.n_frames, 0)
        self.assert_process_gone(proc)
        writer.abort()
        writer.abort()
        self.assertFalse(Path(writer.out_path).exists())

    def test_append_times_out_when_child_does_not_read_stdin(self):
        os.environ["VIDEO_WRITER_FAKE_MODE"] = "no_read"
        writer = self.make_writer("blocked.mp4", height=512, width=512, write_timeout=0.1)
        proc = writer.proc
        large_frame = np.zeros((512, 512, 3), dtype=np.uint8)

        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            writer.append(large_frame)
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 1.0)
        self.assertEqual(writer.n_frames, 0)
        writer.abort()
        writer.abort()
        self.assertLess(time.monotonic() - started, 1.5)
        self.assert_process_gone(proc)
        self.assertFalse(Path(writer.out_path).exists())

    def test_close_times_out_when_child_does_not_exit(self):
        os.environ["VIDEO_WRITER_FAKE_MODE"] = "no_exit"
        writer = self.make_writer("no_exit.mp4", close_timeout=0.1)
        proc = writer.proc
        writer.append(self.frame())

        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            writer.close(announce=False)
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 1.0)
        self.assertEqual(writer.n_frames, 0)
        writer.abort()
        self.assertLess(time.monotonic() - started, 1.5)
        self.assert_process_gone(proc)
        self.assertFalse(Path(writer.out_path).exists())

    def test_concurrent_abort_unblocks_append_and_is_repeatable(self):
        os.environ["VIDEO_WRITER_FAKE_MODE"] = "no_read"
        writer = self.make_writer("concurrent.mp4", height=512, width=512, write_timeout=1.0, abort_timeout=0.5)
        proc = writer.proc
        large_frame = np.zeros((512, 512, 3), dtype=np.uint8)
        append_errors = []

        def append_frame():
            try:
                writer.append(large_frame)
            except BaseException as exc:
                append_errors.append(exc)

        append_thread = threading.Thread(target=append_frame)
        append_thread.start()
        time.sleep(0.03)
        abort_threads = [threading.Thread(target=writer.abort) for _ in range(2)]
        started = time.monotonic()
        for thread in abort_threads:
            thread.start()
        for thread in abort_threads:
            thread.join(timeout=1.0)
            self.assertFalse(thread.is_alive(), "abort did not finish within its deadline")
        append_thread.join(timeout=1.0)
        self.assertFalse(append_thread.is_alive(), "append remained blocked after abort")

        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(writer.n_frames, 0)
        self.assertTrue(append_errors)
        self.assert_process_gone(proc)
        self.assertFalse(Path(writer.out_path).exists())
        writer.abort()


if __name__ == "__main__":
    unittest.main()
