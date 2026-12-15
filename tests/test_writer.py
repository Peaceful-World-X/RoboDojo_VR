from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.writer import RecordingWorker, RecordingBackpressure


class WriterTests(unittest.TestCase):
    def test_bounded_queue_retains_deferred_frame_without_drop(self):
        entered, gate = threading.Event(), threading.Event()
        consumed = []
        def consume(job):
            entered.set()
            gate.wait(timeout=1)
            consumed.append(job)
        worker = RecordingWorker(consume, capacity=1)
        try:
            worker.submit(1)
            self.assertTrue(entered.wait(timeout=1))
            worker.submit(2)
            with self.assertRaises(RecordingBackpressure):
                worker.submit(3)
            self.assertTrue(worker.backpressure)
            self.assertEqual(worker.deferred, 3)
            gate.set()
            worker.drain()
            self.assertEqual(consumed, [1,2,3])
            self.assertFalse(worker.backpressure)
        finally:
            gate.set()
            worker.close()

    def test_worker_error_is_reported_by_save_barrier(self):
        def consume(job):
            raise OSError("disk error")
        worker = RecordingWorker(consume, capacity=2)
        try:
            worker.submit(1)
            with self.assertRaisesRegex(RuntimeError, "disk error"):
                worker.drain()
        finally:
            worker.close()
