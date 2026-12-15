"""Live pass: buttons, task switches, rate, gripper, and official collision.

Clipping is not asserted. Saved frames are the visual check. The log must
not contain a voxel recook, a sampled local hull, or a heap abort.
ConvexDecompositionTask on the first cook of an authored mesh is recorded.
"""
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input"), str(ROOT / "scripts")]
from check_multi_scene import SceneSource, engage, env_to_vr, nearest_rigid, tcp_from_link, wait_follow
from check_switch_view import head_view, link, load_picture, step_hz
from robodojo_vr.operator import command
from robodojo_vr.viewport import picture_difference
from robodojo_vr_input.bridge import run_source

RUN = "vr_official2_20261028"
SCENES = (
    ("stack_bowls", 100, 0, 16),
    ("pack_objects_into_box", 1, 10, 10),
    ("sweep_blocks", 0, 0, 10),
    ("make_toast", 0, 0, 10),
    ("pour_liquid_into_cup", 0, 0, 8),
    ("fill_pen_holder", 0, 0, 10),
    ("swap_T", 0, 0, 10),
    ("fill_egg_holder", 0, 0, 8),
)


class ButtonSource(SceneSource):
    def __init__(self):
        super().__init__()
        self.holds = {}

    def snapshot(self):
        result = super().snapshot()
        now = time.monotonic()
        for side in ("left", "right"):
            for name in ("menu", "primary", "secondary", "axis_click"):
                result[side][name] = self.holds.get((side, name), 0) > now
        return result

    def tap(self, side, name, hold=0.06):
        self.holds[(side, name)] = time.monotonic() + hold
        time.sleep(hold + 0.08)
        self.holds[(side, name)] = 0
        time.sleep(0.08)

    def double(self, side, name):
        self.tap(side, name)
        time.sleep(0.05)
        self.tap(side, name)


def checked(port, name, timeout=120, **fields):
    value = command("127.0.0.1", port, name, timeout=timeout, fields=fields or None)
    if not value.get("ok"):
        raise RuntimeError("%s: %s" % (name, value))
    return value


def log_text():
    path = ROOT / "output" / (RUN + ".log")
    if not path.exists():
        return ""
    return path.read_text(errors="ignore")


def log_count(needle):
    return log_text().count(needle)


def wait_until(port, predicate, timeout, what):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return checked(port, "status", timeout=60)
        time.sleep(0.4)
    raise AssertionError(what)


def jaws(status):
    fingers = ((status.get("actual") or {}).get("right") or {}).get("fingers") or []
    if len(fingers) < 2:
        return None
    return 0.5 * (fingers[0] + fingers[1]), abs(fingers[0] - fingers[1]), fingers


def follow(port, source, picture):
    before = engage(port, source)
    image = head_view(load_picture(picture))
    moved, distance, diff = wait_follow(port, source, picture, before, image, 25)
    return {
        "moved_m": round(distance, 4),
        "changed_fraction": diff.get("changed_fraction"),
        "step_hz": round(step_hz(moved), 2),
        "wall_control_hz": (moved.get("timing") or {}).get("wall_control_hz"),
        "stage_ms": (moved.get("timing") or {}).get("stage_recent_mean_ms"),
        "task": moved.get("task"),
        "layout": moved.get("layout"),
    }


def grasp_once(port, source, picture, shots, label):
    status = engage(port, source)
    name, pos, _origin = nearest_rigid(status)
    goal = [pos[0], pos[1], pos[2] + 0.02]
    for _ in range(60):
        status = checked(port, "status")
        wrist = ((status.get("actual") or {}).get("right") or {}).get("link6")
        if not wrist:
            break
        tcp = tcp_from_link(wrist)
        error = [goal[i] - tcp[i] for i in range(3)]
        if max(abs(value) for value in error) < 0.02:
            break
        step = [max(-0.008, min(0.008, value)) for value in error]
        source.travel = [source.travel[i] + env_to_vr(step)[i] for i in range(3)]
        time.sleep(0.28)
    source.trigger = 1.0
    series = []
    end = time.monotonic() + 2.0
    while time.monotonic() < end:
        status = checked(port, "status")
        sample = jaws(status)
        if sample is not None:
            series.append(sample[2])
        time.sleep(0.2)
    time.sleep(0.3)
    dest = shots / ("%s-grasp.png" % label)
    shutil.copyfile(picture, dest)
    means = [0.5 * (pair[0] + pair[1]) for pair in series]
    gaps = [abs(pair[0] - pair[1]) for pair in series]
    tail = gaps[-4:] if len(gaps) >= 4 else gaps
    return {
        "object": name,
        "means_min_m": None if not means else round(min(means), 4),
        "held_gap_m": None if not tail else round(max(tail), 4),
        "closed_on_object": bool(means) and 0.004 < min(means) <= 0.036,
        "picture": str(dest),
    }


def switch_to(port, source, task, seed, layout):
    checked(port, "pause")
    checked(port, "discard")
    source.generation += 1
    source.reanchor()
    source.trigger = 0.0
    source.travel = [0.0, 0.0, 0.0]
    return checked(port, "select", timeout=600, task=task, seed=seed, layout=layout)


def main():
    port = 60063
    picture = ROOT / "output" / RUN / "view-live.png"
    shots = ROOT / "reports" / "vr-align"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = ButtonSource()
    threading.Thread(target=lambda: run_source(source, port=port, stop=stop, logger=lambda *a, **k: None), daemon=True).start()
    report = {"passed": False, "buttons": {}, "scenes": [], "grasps": [], "log": {}, "problems": []}
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                status = checked(port, "status")
                if status.get("input_connected") and status.get("viewport_camera_valid") is True:
                    break
            except (OSError, RuntimeError, TimeoutError):
                status = None
            if time.monotonic() > deadline:
                raise TimeoutError("simulator did not present a live viewport")
            time.sleep(0.5)
        source.release_until = 0.0
        time.sleep(0.4)
        source.tap("left", "menu")
        started = wait_until(port, lambda: log_count('"command": "toggle_pause"') >= 1, 8, "menu resume")
        if started.get("phase") != "running":
            raise AssertionError("menu did not start")
        report["buttons"]["menu_resume"] = True
        first = follow(port, source, picture)
        report["scenes"].append(first)
        if first["step_hz"] < 16 or first["moved_m"] < 0.05 or (first["changed_fraction"] or 0) < 0.008:
            report["problems"].append("stack_bowls motion: %s" % first)
        Image.fromarray(np.asarray(head_view(load_picture(picture)))).save(shots / "stack_bowls.png")
        homes = log_count('"command": "return_home_right", "ok": true')
        source.tap("right", "axis_click")
        wait_until(port, lambda: log_count('"command": "return_home_right", "ok": true') > homes, 8, "stick home")
        report["buttons"]["return_home_right"] = True
        pauses = log_count('"reason": "operator_paused"')
        source.tap("left", "menu")
        paused = wait_until(port, lambda: log_count('"reason": "operator_paused"') > pauses, 8, "menu pause")
        if paused.get("phase") != "paused":
            raise AssertionError("menu did not pause")
        report["buttons"]["menu_pause"] = True
        discards = log_count('"command": "discard"')
        source.double("right", "secondary")
        wait_until(port, lambda: log_count('"command": "discard"') > discards, 8, "discard")
        report["buttons"]["discard"] = True
        resets = log_count('"event": "layout_reset"')
        source.double("left", "secondary")
        wait_until(port, lambda: log_count('"event": "layout_reset"') > resets, 20, "reset")
        time.sleep(0.8)
        reset = checked(port, "status")
        home_gap = math.dist(link(started), link(reset))
        report["buttons"]["reset"] = {"home_gap_m": round(home_gap, 4)}
        if home_gap > 0.05:
            raise AssertionError("reset did not return home: %s" % home_gap)
        for task, seed, layout, minimum in SCENES[1:]:
            switch_to(port, source, task, seed, layout)
            row = follow(port, source, picture)
            row["minimum_hz"] = minimum
            report["scenes"].append(row)
            Image.fromarray(np.asarray(head_view(load_picture(picture)))).save(shots / ("%s.png" % task))
            if row["step_hz"] < minimum or row["moved_m"] < 0.05 or (row["changed_fraction"] or 0) < 0.008:
                report["problems"].append("%s switch: %s" % (task, row))
            if task == "pack_objects_into_box":
                report["grasps"].append({"label": "car", **grasp_once(port, source, picture, shots, "car")})
        switch_to(port, source, "stack_blocks", 0, 0)
        report["grasps"].append({"label": "block", **grasp_once(port, source, picture, shots, "block")})
        block = report["grasps"][-1]
        if not block["closed_on_object"] or (block["held_gap_m"] or 1) > 0.008:
            report["problems"].append("block grasp: %s" % block)
        text = log_text()
        report["log"] = {
            "ConvexDecompositionTask": text.count("ConvexDecompositionTask"),
            "cavity_sdf": text.count("cavity_sdf"),
            "collision_coarse": text.count("collision_coarse "),
            "voxels_200000": text.count("voxels=200000"),
            "malloc": text.count("malloc(): unaligned tcache chunk detected"),
            "invalid_physx": text.count("Invalid PhysX transform"),
        }
        rewritten = {key: report["log"][key] for key in (
            "cavity_sdf", "collision_coarse", "voxels_200000", "malloc", "invalid_physx")}
        if any(rewritten.values()):
            report["problems"].append("official collision log: %s" % report["log"])
        report["passed"] = not report["problems"]
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        (shots / "align-pass.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
