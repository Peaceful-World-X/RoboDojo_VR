"""Bounded recording worker. It receives owned CPU images, never Isaac objects."""
import queue
import threading
import time


class RecordingBackpressure(RuntimeError):
    pass


class RecordingWorker:
    def __init__(self, consume, capacity=32):
        self.queue = queue.Queue(capacity)
        self.consume = consume
        self.deferred = None
        self.error = None
        self.backpressure = False
        self.stop = threading.Event()
        self.peak = 0
        self.thread = threading.Thread(target=self._run, name="vr-recording-writer", daemon=True)
        self.thread.start()

    def submit(self, job):
        if self.error:
            raise RuntimeError(self.error)
        if self.deferred is not None:
            raise RecordingBackpressure("Recording is paused with a deferred frame")
        try:
            self.queue.put_nowait(job)
            self.peak = max(self.peak, self.queue.qsize())
        except queue.Full:
            # One extra owned frame is retained. Nothing is silently dropped.
            self.deferred = job
            self.backpressure = True
            raise RecordingBackpressure("Recording queue full; operator resume required")

    def drain(self, timeout=120):
        deadline = time.monotonic() + timeout
        if self.deferred is not None and not self.error:
            self.queue.put(self.deferred, timeout=max(0, deadline-time.monotonic()))
            self.deferred = None
        while self.queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(.01)
        if self.queue.unfinished_tasks:
            raise TimeoutError("Recording writer did not finish")
        if self.error:
            raise RuntimeError(self.error)
        self.backpressure = False

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("Recording worker did not stop")

    def _run(self):
        while not self.stop.is_set() or not self.queue.empty():
            try:
                job = self.queue.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                if self.error is None:
                    self.consume(job)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.queue.task_done()
