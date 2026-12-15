"""Mock-headset push: drive one hand into the nearest rigid object and record the result.

The source name stays ``mock`` so the simulator accepts the stream. Grip starts
released, then closes the clutch, then walks the TCP from outside the object
into its shell.
"""
import argparse
import copy
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input")]
from robodojo_vr.mapping import compose, inverse, pose, rotate
from robodojo_vr.operator import command
from robodojo_vr_input.bridge import run_source
from robodojo_vr_input.sources import MockSource


def env_to_vr(delta, rotation, scale):
    return rotate(inverse(rotation), np.asarray(delta, dtype=float) / scale)


class PushSource(MockSource):
    def __init__(self, arm, rotation, scale, origin_tcp, outside, into):
        super().__init__()
        self.arm = arm
        self.rotation = np.asarray(rotation, dtype=float)
        self.scale = float(scale)
        self.origin = np.asarray(origin_tcp, dtype=float)
        self.goal = self.origin.copy()
        self.release_until = time.monotonic() + 3600

    def snapshot(self):
        result = super().snapshot()
        now = time.monotonic()
        released = now < self.release_until
        vr = env_to_vr(self.goal - self.origin, self.rotation, self.scale)
        for side in ("left", "right"):
            result[side]["grip"] = 0.0 if released else 1.0
            result[side]["trigger"] = 0.0
            result[side]["pose"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        result[self.arm]["pose"][0] = float(vr[0])
        result[self.arm]["pose"][1] = float(vr[1])
        result[self.arm]["pose"][2] = float(vr[2])
        return result


def checked(port, name, timeout=120):
    value = command("127.0.0.1", port, name, timeout=timeout)
    if not value.get("ok"):
        raise RuntimeError(f"{name}: {value}")
    return value


def tcp_of(link, offset):
    return compose(pose(link), pose(offset))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=60063)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((ROOT / "config/vr.json").read_text())
    rotation = np.asarray(config["vr_to_env_quaternion_wxyz"], dtype=float)
    offset = np.asarray(config["link6_to_tcp"], dtype=float)
    scale = float(config["translation_scale"])
    deadline = time.monotonic() + 60
    status = None
    while time.monotonic() < deadline:
        try:
            status = checked(args.port, "status", timeout=10)
        except (OSError, RuntimeError, TimeoutError):
            time.sleep(1)
            continue
        if status.get("scene_poses") and status.get("actual", {}).get("right"):
            break
        time.sleep(1)
    if not status or not status.get("scene_poses"):
        raise RuntimeError(f"Scene poses unavailable: {status}")
    poses = []
    for row in status["scene_poses"]:
        if row.get("kind") != "Rigid" or not row.get("pos"):
            continue
        poses.append((row.get("label") or row.get("name"), np.asarray(row["pos"], dtype=float)))
    if not poses:
        raise RuntimeError(f"No rigid poses: {status['scene_poses']}")
    arms = {}
    for side in ("left", "right"):
        link = status["actual"][side]["link6"]
        arms[side] = tcp_of(link, offset)
    best = None
    for side, tcp in arms.items():
        for label, pos in poses:
            distance = float(np.linalg.norm(tcp[:3] - pos))
            if best is None or distance < best[0]:
                best = (distance, side, tcp, label, pos)
    _distance, side, tcp, label, pos = best
    away = tcp[:2] - pos[:2]
    norm = float(np.linalg.norm(away))
    away = np.array([1.0, 0.0]) if norm < 1e-4 else away / norm
    outside = np.array([pos[0] + away[0] * 0.14, pos[1] + away[1] * 0.14, pos[2] + 0.05])
    into = np.array([pos[0] + away[0] * 0.03, pos[1] + away[1] * 0.03, pos[2] + 0.05])
    source = PushSource(side, rotation, scale, tcp[:3], outside, into)
    stop = threading.Event()
    thread = threading.Thread(target=lambda: run_source(source, port=args.port, stop=stop, duration=20), daemon=True)
    thread.start()
    samples = []
    try:
        time.sleep(0.4)
        paused = checked(args.port, "status", timeout=10)
        if paused.get("phase") == "paused":
            checked(args.port, "resume")
        source.release_until = time.monotonic() + 0.8
        end = time.monotonic() + 18.0
        side_vec = np.array([-away[1], away[0], 0.0])
        while time.monotonic() < end:
            current = checked(args.port, "status", timeout=10)
            link_now = current.get("actual", {}).get(side, {}).get("link6")
            pressing = time.monotonic() < source.release_until + 8.0
            if time.monotonic() > source.release_until + 0.5:
                elapsed = time.monotonic() - (source.release_until + 0.5)
                travel = min(0.08 * elapsed, 0.28)
                if pressing:
                    source.goal = source.origin + np.array([away[0] * -travel, away[1] * -travel, -min(0.02 * elapsed, 0.04)])
                else:
                    slide = min(0.08 * max(elapsed - 8.0, 0.0), 0.12)
                    source.goal = source.origin + np.array([
                        away[0] * -0.2 + side_vec[0] * slide,
                        away[1] * -0.2 + side_vec[1] * slide,
                        -0.04,
                    ])
            moved = []
            for row in current.get("scene_poses") or []:
                if (row.get("label") or row.get("name")) != label:
                    continue
                moved.append(float(np.linalg.norm(np.asarray(row["pos"], dtype=float) - pos)))
            link = current.get("actual", {}).get(side, {}).get("link6")
            hand = tcp_of(link, offset)[:3] if link else None
            gap = float(np.linalg.norm(hand - pos)) if hand is not None else None
            diag = (current.get("controller") or {}).get(side, {})
            samples.append({
                "t": round(time.monotonic(), 3),
                "frames": current.get("frames"),
                "phase": current.get("phase"),
                "hz": (current.get("timing") or {}).get("wall_control_hz"),
                "motion_state": diag.get("motion_state"),
                "clutch": diag.get("clutch"),
                "ik_status": diag.get("ik_status"),
                "stage": "press" if pressing else "slide",
                "object_move_m": None if not moved else round(moved[0], 4),
                "tcp_to_object_m": None if gap is None else round(gap, 4),
            })
            time.sleep(0.4)
        final = checked(args.port, "status", timeout=10)
        discarded = checked(args.port, "discard", timeout=60)
    finally:
        stop.set()
        thread.join(timeout=5)
    press = [row for row in samples if row.get("stage") == "press"]
    slide = [row for row in samples if row.get("stage") == "slide"]
    moves = [row["object_move_m"] for row in samples if row["object_move_m"] is not None]
    gaps = [row["tcp_to_object_m"] for row in press if row["tcp_to_object_m"] is not None]
    slide_moves = [row["object_move_m"] for row in slide if row["object_move_m"] is not None]
    holds = sum(row["motion_state"] == "contact_hold" for row in samples)
    hz = [row["hz"] for row in samples if isinstance(row["hz"], (int, float)) and row["hz"] > 0]
    report = {
        "arm": side,
        "object": label,
        "object_pos": pos.tolist(),
        "outside": outside.tolist(),
        "into": into.tolist(),
        "frames": final.get("frames"),
        "max_object_move_m": None if not moves else max(moves),
        "press_min_tcp_to_object_m": None if not gaps else min(gaps),
        "slide_max_object_move_m": None if not slide_moves else max(slide_moves),
        "min_tcp_to_object_m": None if not gaps else min(gaps),
        "contact_hold_samples": holds,
        "samples": len(samples),
        "hz_median": None if not hz else float(np.median(hz)),
        "discarded": bool(discarded.get("ok")),
        "trace": samples,
    }
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in report if key != "trace"}, indent=2))


if __name__ == "__main__":
    main()
