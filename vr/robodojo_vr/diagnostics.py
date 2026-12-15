"""Opt-in stage journal and native watchdog for simulator hang diagnosis."""
import contextlib
import faulthandler
import functools
import json
import os
from pathlib import Path
import signal
import threading
import time


class RuntimeProbe:
    def __init__(self, directory=None, timeout_s=30.0, interval_s=1.0):
        self.enabled = directory is not None
        if not self.enabled:
            return
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.timeout_s, self.interval_s = timeout_s, interval_s
        self.lock = threading.RLock()
        self.main_thread = threading.get_ident()
        self.active = {}
        self.context = {}
        self.sequence = 0
        self.last_sync = 0.0
        self.last_watchdog = 0.0
        self.main_progress_monotonic_ns = time.monotonic_ns()
        self.closed = False
        self.journal = (self.directory / "stages.jsonl").open("xb", buffering=0)
        self.stacks = (self.directory / "threads.log").open("xb", buffering=0)
        self.previous_signal = signal.getsignal(signal.SIGUSR2)
        faulthandler.register(signal.SIGUSR2, file=self.stacks, all_threads=True)
        self._event("probe.start", force=True)

    def _event(self, event, force=False, **values):
        with self.lock:
            if self.closed:
                return
            now = time.monotonic()
            self.sequence += 1
            row = {"event": event, "sequence": self.sequence, "pid": os.getpid(),
                   "thread_id": threading.get_ident(), "thread": threading.current_thread().name,
                   "time_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), **values}
            raw = (json.dumps(row, allow_nan=False) + "\n").encode()
            self.journal.write(raw)
            if threading.get_ident() == self.main_thread:
                self.main_progress_monotonic_ns = row["monotonic_ns"]
            if force or now - self.last_sync >= self.interval_s:
                os.fsync(self.journal.fileno())
                snapshot = {"pid": os.getpid(), "monotonic_ns": row["monotonic_ns"],
                            "main_progress_monotonic_ns": self.main_progress_monotonic_ns,
                            "time_ns": row["time_ns"], "sequence": self.sequence,
                            "context": self.context,
                            "active": {str(k): v for k, v in self.active.items()},
                            "last_event": event, **values}
                temporary = self.directory / "heartbeat.json.tmp"
                with temporary.open("w") as f:
                    json.dump(snapshot, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary, self.directory / "heartbeat.json")
                self.last_sync = now
            # This native timer can dump stacks even if a C extension holds the GIL.
            if threading.get_ident() == self.main_thread and (force or now - self.last_watchdog >= self.interval_s):
                timeout = self.timeout_s
                if self.active.get(self.main_thread):
                    timeout = self.active[self.main_thread][-1]["timeout_s"]
                faulthandler.dump_traceback_later(timeout, repeat=True, file=self.stacks)
                self.last_watchdog = now

    def checkpoint(self, **context):
        if not self.enabled:
            return
        with self.lock:
            self.context.update(context)
        if time.monotonic() - self.last_sync >= self.interval_s:
            self._event("heartbeat")

    @contextlib.contextmanager
    def span(self, name, *, critical=False, timeout_s=None):
        if not self.enabled:
            yield
            return
        ident = threading.get_ident()
        started = time.monotonic_ns()
        entry = {"stage": name, "started_monotonic_ns": started,
                 "timeout_s": timeout_s or self.timeout_s}
        with self.lock:
            self.active.setdefault(ident, []).append(entry)
        self._event("stage.begin", stage=name, force=critical)
        error = None
        try:
            yield
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with self.lock:
                stack = self.active[ident]
                stack.pop()
                if not stack:
                    self.active.pop(ident)
            self._event("stage.error" if error else "stage.end", stage=name,
                        elapsed_ms=(time.monotonic_ns() - started) / 1e6,
                        error=error, force=critical or error is not None)

    def wrap(self, name, function, *, critical=False, timeout_s=None):
        if not self.enabled:
            return function
        @functools.wraps(function)
        def measured(*args, **kwargs):
            with self.span(name, critical=critical, timeout_s=timeout_s):
                return function(*args, **kwargs)
        return measured

    def close(self):
        if not self.enabled or self.closed:
            return
        self._event("probe.close", force=True)
        faulthandler.cancel_dump_traceback_later()
        faulthandler.unregister(signal.SIGUSR2)
        signal.signal(signal.SIGUSR2, self.previous_signal)
        with self.lock:
            self.closed = True
            self.journal.close()
            self.stacks.close()
