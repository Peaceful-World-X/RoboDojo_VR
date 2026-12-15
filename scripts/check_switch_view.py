"""After a task switch, the viewport must stay live and the picture must follow the arm.

The headset is not required. A synthetic controller engages the clutch and walks
the hand. The check fails if the camera binding dies, the wrist stays put, or
the displayed frame does not change.
"""
import argparse
import io
import json
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input")]
from robodojo_vr.operator import command
from robodojo_vr.viewport import picture_difference
from robodojo_vr_input.sources import MockSource
from robodojo_vr_input.bridge import run_source


class MovingSource(MockSource):
    def __init__(self):
        super().__init__()
        self.release_until = float("inf")
        self.generation = 1
        self.drive = 0.0

    def snapshot(self):
        result = super().snapshot()
        result["connection_generation"] = self.generation
        elapsed = (result["received_monotonic_ns"] - self.started_ns) / 1e9
        gripped = time.monotonic() >= self.release_until
        for side, sign in (("left", -1), ("right", 1)):
            hand = result[side]
            hand["grip"] = 1.0 if gripped else 0.0
            hand["trigger"] = 0.0
            hand["pose"][0] = sign * 0.2 + (self.drive if side == "right" else 0.0)
            hand["pose"][1] = 1.0 + 0.02 * math.sin(elapsed)
            hand["pose"][2] = 0.15
        return result

    def reanchor(self):
        self.release_until = time.monotonic() + 0.4


def checked(port, name, timeout=120, **fields):
    value = command("127.0.0.1", port, name, timeout=timeout, fields=fields or None)
    if not value.get("ok"):
        raise RuntimeError("%s: %s" % (name, value))
    return value


def link(status, side="right"):
    return status["actual"][side]["link6"][:3]


def load_picture(path):
    last = None
    for _ in range(8):
        try:
            data = Path(path).read_bytes()
            if len(data) < 1000:
                time.sleep(0.05)
                continue
            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except (OSError, ValueError) as exc:
            last = exc
            time.sleep(0.05)
    raise OSError("could not read %s: %s" % (path, last))


def wait_picture(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if Path(path).exists() and Path(path).stat().st_size > 1000:
            return
        time.sleep(0.2)
    raise TimeoutError("operator picture was not written: %s" % path)


def head_view(image):
    """Center head-camera slot of the operator composite. Side views stay out of the score."""
    from robodojo_vr.side_view import HEAD_H, HEAD_W, SIDE_W
    image = np.asarray(image)
    if image.shape[1] < SIDE_W + HEAD_W or image.shape[0] < HEAD_H:
        return image
    return image[:HEAD_H, SIDE_W:SIDE_W + HEAD_W]


def step_hz(status):
    """How fast a moving command finishes. Wall time also counts status polls and pauses."""
    stages = ((status or {}).get("timing") or {}).get("stage_recent_mean_ms") or {}
    total = sum(float(stages.get(name) or 0) for name in ("ik", "observation_recording", "take_action"))
    if total <= 0:
        return 0.0
    return 1000.0 / total


def wait_motion(port, source, before, picture, timeout, save_dir, label):
    wait_picture(picture, timeout)
    # Resume clears the clutch. The grip has to drop, then press, or the arm holds.
    source.drive = 0.0
    checked(port, "resume")
    source.release_until = time.monotonic() + 0.8
    time.sleep(1.0)
    source.release_until = 0.0
    time.sleep(0.4)
    before_image = head_view(load_picture(picture))
    stable_deadline = time.monotonic() + 8
    while time.monotonic() < stable_deadline:
        time.sleep(0.6)
        nxt = head_view(load_picture(picture))
        if (picture_difference(before_image, nxt).get("changed_fraction") or 1) < 0.02:
            before_image = nxt
            break
        before_image = nxt
    before_mtime = Path(picture).stat().st_mtime
    started = time.monotonic()
    last = None
    diff = None
    after_image = None
    while time.monotonic() - started < timeout:
        source.drive = min(0.35, (time.monotonic() - started) * 0.05)
        time.sleep(0.5)
        last = checked(port, "status")
        if last.get("phase") != "running":
            continue
        if Path(picture).stat().st_mtime <= before_mtime:
            continue
        after_image = head_view(load_picture(picture))
        diff = picture_difference(before_image, after_image)
        moved = math.dist(link(before), link(last))
        clutch = ((last.get("controller") or {}).get("right") or {}).get("clutch")
        if moved >= 0.05 and (diff.get("changed_fraction") or 0) >= 0.008:
            folder = Path(save_dir)
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(before_image).save(folder / ("%s-before.png" % label))
            Image.fromarray(after_image).save(folder / ("%s-after.png" % label))
            return last, moved, diff
        before_mtime = Path(picture).stat().st_mtime
        last["_clutch"] = clutch
    if after_image is not None:
        folder = Path(save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(before_image).save(folder / ("%s-before.png" % label))
        Image.fromarray(after_image).save(folder / ("%s-after.png" % label))
    moved = None if last is None else round(math.dist(link(before), link(last)), 4)
    raise AssertionError("picture did not follow the arm (%s): moved=%s clutch=%s diff=%s phase=%s" % (
        label, moved, None if last is None else last.get("_clutch"), diff,
        None if last is None else last.get("phase")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=60063)
    parser.add_argument("--task", default="pack_objects_into_box")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--picture", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    stop = threading.Event()
    source = MovingSource()
    outcome = {}

    def forward():
        outcome["input"] = run_source(source, port=args.port, stop=stop, logger=lambda *a, **k: None)

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    report = {"passed": False, "task": args.task}
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                status = checked(args.port, "status")
                if status.get("input_connected") and status.get("viewport_camera_valid") is True:
                    break
            except (OSError, RuntimeError, TimeoutError):
                status = None
            if time.monotonic() > deadline:
                raise TimeoutError("simulator did not present a live viewport: %s" % status)
            time.sleep(0.5)
        report["before"] = {
            "task": status.get("task"),
            "viewport_camera": status.get("viewport_camera"),
        }
        shots = args.report.parent
        first, first_moved, first_diff = wait_motion(
            args.port, source, status, args.picture, args.timeout, shots, "initial")
        first_rate = step_hz(first)
        report["before_switch"] = {
            "moved_m": round(first_moved, 4),
            "changed_fraction": first_diff.get("changed_fraction"),
            "viewport_camera_valid": first.get("viewport_camera_valid"),
            "wall_control_hz": (first.get("timing") or {}).get("wall_control_hz"),
            "step_hz": round(first_rate, 2),
            "stage_ms": (first.get("timing") or {}).get("stage_recent_mean_ms"),
        }
        if first_rate < 16:
            raise AssertionError("teleop step rate %.2f Hz is still stepped" % first_rate)
        checked(args.port, "pause")
        checked(args.port, "discard")
        source.drive = 0.0
        source.generation += 1
        selected = checked(args.port, "select", timeout=180, task=args.task, seed=0, layout=0)
        report["select"] = {"task": selected.get("task"), "phase": selected.get("phase")}
        after = checked(args.port, "status")
        if after.get("task") != args.task:
            raise AssertionError("switch stayed on %s" % after.get("task"))
        if after.get("viewport_camera_valid") is not True:
            raise AssertionError("viewport camera died after switch: %s" % after.get("viewport_camera"))
        report["after_switch"] = {
            "task": after.get("task"),
            "viewport_camera": after.get("viewport_camera"),
            "picture_checksum": after.get("picture_checksum"),
            "link": [round(value, 4) for value in link(after)],
        }
        moved, distance, after_diff = wait_motion(
            args.port, source, after, args.picture, args.timeout, shots, "switched")
        if moved.get("viewport_camera_valid") is not True:
            raise AssertionError("viewport camera died while the arm was moving")
        hz = (moved.get("timing") or {}).get("wall_control_hz") or 0
        rate = step_hz(moved)
        report["after_motion"] = {
            "moved_m": round(distance, 4),
            "changed_fraction": after_diff.get("changed_fraction"),
            "viewport_camera": moved.get("viewport_camera"),
            "wall_control_hz": hz,
            "step_hz": round(rate, 2),
            "stage_ms": (moved.get("timing") or {}).get("stage_recent_mean_ms"),
            "link": [round(value, 4) for value in link(moved)],
        }
        if rate < 10:
            raise AssertionError("after the switch the step rate %.2f Hz is still stepped (wall %.2f Hz)" % (rate, hz))
        report["passed"] = True
    finally:
        try:
            command("127.0.0.1", args.port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        thread.join(timeout=5)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
