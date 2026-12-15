import json
import math
import os
from pathlib import Path
import select
import subprocess
import threading
import time
from typing import Any

import numpy as np


def format_video_saved_message(
    path: str,
    n_frames: int,
    width: int,
    height: int,
    fps: float,
) -> str:
    return (
        f"🎬 Video is saved to `{path}`, containing "
        f"\033[94m{n_frames}\033[0m frames at {width}×{height} "
        f"resolution and {fps} FPS."
    )


class VideoStreamWriter:
    """Stream frames to an mp4 through a persistent ffmpeg pipe.

    Keeps a single ffmpeg process alive and flushes each frame to disk as soon
    as it arrives, so an episode's frames are never all held in memory at once.
    Use ``append`` per frame, then ``close`` to finalize a valid file or
    ``abort`` to discard the partial output.

    The pipe is deliberately managed as a non-blocking file descriptor.  A
    child process that stops consuming stdin must therefore make ``append``
    fail within ``write_timeout`` instead of wedging the recording loop.
    """

    def __init__(
        self,
        out_path: str,
        height: int,
        width: int,
        channels: int,
        fps: float = 30.0,
        is_rgb: bool = True,
        *,
        write_timeout: float = 30.0,
        close_timeout: float = 30.0,
        abort_timeout: float = 5.0,
    ) -> None:
        if channels == 3:
            pixel_format = "rgb24" if is_rgb else "bgr24"
        elif channels == 4:
            pixel_format = "rgba"
        else:
            raise ValueError(f"Unsupported channel count for video: {channels}")

        self.out_path = out_path
        self.height = height
        self.width = width
        self.channels = channels
        self.fps = fps
        self.n_frames = 0
        self.write_timeout = self._validate_timeout("write_timeout", write_timeout)
        self.close_timeout = self._validate_timeout("close_timeout", close_timeout)
        self.abort_timeout = self._validate_timeout("abort_timeout", abort_timeout)

        self._lock = threading.RLock()
        self._writes_done = threading.Condition(self._lock)
        self._active_writes = 0
        self._state = "open"
        self._error: BaseException | None = None
        self._stdin_fd: int | None = None
        self._stdin_closed = False
        self.proc: subprocess.Popen | None = None

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                pixel_format,
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                out_path,
            ],
            stdin=subprocess.PIPE,
            bufsize=0,
        )
        try:
            if self.proc.stdin is None:
                raise OSError("ffmpeg stdin pipe was not created")
            self._stdin_fd = self.proc.stdin.fileno()
            os.set_blocking(self._stdin_fd, False)
        except BaseException:
            self._kill_process(self.proc)
            self._wait_process(self.proc, time.monotonic() + self.abort_timeout)
            self.proc = None
            raise

    @staticmethod
    def _validate_timeout(name: str, value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return value

    @staticmethod
    def _kill_process(proc: subprocess.Popen | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.kill()
        except (OSError, ProcessLookupError):
            pass

    @staticmethod
    def _wait_process(proc: subprocess.Popen | None, deadline: float) -> int | None:
        """Poll a child until ``deadline`` without ever doing an unbounded wait."""
        if proc is None:
            return 0
        while True:
            returncode = proc.poll()
            if returncode is not None:
                return returncode
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(remaining, 0.01))

    def _wait_for_writes(self, deadline: float) -> bool:
        with self._lock:
            while self._active_writes:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._writes_done.wait(timeout=remaining)
            return True

    def _close_stdin_if_idle(self, proc: subprocess.Popen | None) -> None:
        with self._lock:
            if self._active_writes or self._stdin_closed:
                return
            if proc is not None and self.proc is not proc:
                return
            stdin = proc.stdin if proc is not None else None
            self._stdin_closed = True
            self._stdin_fd = None
        if stdin is not None:
            try:
                stdin.close()
            except (OSError, ValueError):
                pass

    def _set_failed(self, error: BaseException) -> None:
        with self._lock:
            if self._state not in ("aborting", "aborted", "closed"):
                self._state = "failed"
                self._error = error
                self.n_frames = 0
            self._writes_done.notify_all()

    def append(self, frame: np.ndarray) -> None:
        if (
            frame.ndim != 3
            or frame.shape[0] != self.height
            or frame.shape[1] != self.width
            or frame.shape[2] != self.channels
        ):
            raise ValueError(
                f"Frame shape {tuple(frame.shape)} does not match writer "
                f"({self.height}x{self.width}x{self.channels})."
            )
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        payload = memoryview(frame).cast("B")

        with self._lock:
            if self._state != "open":
                if self._error is not None:
                    raise RuntimeError("VideoStreamWriter is no longer usable.") from self._error
                raise RuntimeError("Cannot append to a closed VideoStreamWriter.")
            if self.proc is None or self._stdin_fd is None:
                raise RuntimeError("Cannot append to a closed VideoStreamWriter.")
            proc = self.proc
            fd = self._stdin_fd
            self._active_writes += 1

        deadline = time.monotonic() + self.write_timeout
        write_error: BaseException | None = None
        complete = False
        try:
            offset = 0
            while offset < len(payload):
                with self._lock:
                    if self._state == "aborting" or self.proc is not proc or self._stdin_fd != fd:
                        raise RuntimeError("VideoStreamWriter was aborted while appending a frame.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out writing a video frame to `{self.out_path}`.")
                try:
                    _, writable, exceptional = select.select([], [fd], [fd], remaining)
                except InterruptedError:
                    continue
                if exceptional and not writable:
                    raise BrokenPipeError("ffmpeg stdin pipe failed while writing a frame")
                if not writable:
                    raise TimeoutError(f"Timed out writing a video frame to `{self.out_path}`.")
                try:
                    written = os.write(fd, payload[offset:])
                except BlockingIOError:
                    continue
                except BrokenPipeError as exc:
                    raise OSError(f"ffmpeg exited while writing `{self.out_path}`.") from exc
                if written <= 0:
                    raise OSError(f"ffmpeg stdin closed while writing `{self.out_path}`.")
                offset += written
            complete = True
        except BaseException as exc:
            write_error = exc
            self._set_failed(exc)
            # Killing first wakes another thread that may currently be in a
            # select/os.write operation.  The fd remains open until that
            # thread decrements _active_writes, so it cannot be reused early.
            self._kill_process(proc)
        finally:
            with self._lock:
                accepted = complete and self._state in ("open", "closing")
                if accepted:
                    self.n_frames += 1
                elif not complete:
                    self.n_frames = 0
                self._active_writes -= 1
                self._writes_done.notify_all()

        if write_error is not None:
            raise write_error
        if not accepted:
            raise RuntimeError("VideoStreamWriter was aborted while appending a frame.")

    def close(self, *, announce: bool = True) -> None:
        deadline = time.monotonic() + self.close_timeout
        with self._lock:
            if self._state in ("closed", "aborted", "aborting"):
                return
            proc = self.proc
            if self._state == "open":
                self._state = "closing"
            failure = self._error if self._state == "failed" else None

        if proc is None:
            if failure is not None:
                raise failure
            return

        if failure is None and not self._wait_for_writes(deadline):
            failure = TimeoutError(f"Timed out waiting for video writes to finish for `{self.out_path}`.")
            self._set_failed(failure)

        if failure is not None:
            self._kill_process(proc)
            self._wait_for_writes(deadline)
            self._close_stdin_if_idle(proc)
            returncode = self._wait_process(proc, deadline)
            if returncode is not None:
                with self._lock:
                    if self.proc is proc:
                        self.proc = None
            raise failure

        with self._lock:
            if self._state == "aborting":
                return
            if self._state == "failed":
                failure = self._error
        if failure is not None:
            self._kill_process(proc)
            self._wait_for_writes(deadline)
            self._close_stdin_if_idle(proc)
            self._wait_process(proc, deadline)
            raise failure

        self._close_stdin_if_idle(proc)
        returncode = self._wait_process(proc, deadline)
        if returncode is None:
            failure = TimeoutError(f"Timed out finalizing video `{self.out_path}`.")
            self._set_failed(failure)
            self._kill_process(proc)
            self._wait_process(proc, deadline)
            raise failure
        if returncode != 0:
            failure = OSError(f"ffmpeg failed while finalizing `{self.out_path}` (exit code {returncode}).")
            self._set_failed(failure)
            with self._lock:
                if self.proc is proc:
                    self.proc = None
            raise failure

        with self._lock:
            if self._state == "aborting":
                return
            self._state = "closed"
            if self.proc is proc:
                self.proc = None
        if announce:
            print(
                format_video_saved_message(
                    self.out_path,
                    self.n_frames,
                    self.width,
                    self.height,
                    self.fps,
                )
            )

    def abort(self) -> None:
        """Terminate ffmpeg, wait briefly for active writes, and remove output."""
        deadline = time.monotonic() + self.abort_timeout
        with self._lock:
            if self._state == "closed":
                return
            self._state = "aborting"
            self.n_frames = 0
            proc = self.proc

        # Do this before waiting for active writers.  Closing stdin first can
        # leave a writer blocked while holding the only path to cleanup.
        self._kill_process(proc)
        writes_done = self._wait_for_writes(deadline)
        if writes_done:
            self._close_stdin_if_idle(proc)
        returncode = self._wait_process(proc, deadline)
        if returncode is not None:
            with self._lock:
                if self.proc is proc:
                    self.proc = None
            try:
                if os.path.exists(self.out_path):
                    os.remove(self.out_path)
            except OSError:
                pass
        with self._lock:
            self._state = "aborted"
            self._writes_done.notify_all()


def save_json(
    data: Any,
    path: str | os.PathLike,
    overwrite: bool = True,
    make_dirs: bool = True,
    sort_keys: bool = False,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> None:
    p = Path(path)

    if make_dirs:
        p.parent.mkdir(parents=True, exist_ok=True)

    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} already exists and overwrite=False")

    tmp = p.with_suffix(p.suffix + ".tmp")

    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(
                data,
                f,
                ensure_ascii=ensure_ascii,
                sort_keys=sort_keys,
                indent=indent,
            )
            f.write("\n")
        os.replace(tmp, p)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        finally:
            raise
