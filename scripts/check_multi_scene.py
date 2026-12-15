"""Switch several tasks, confirm the picture follows, and close on an object.

A synthetic controller is enough. The check fails if a switch drops the camera,
the wrist stays put, or the displayed head view does not change. Grasp tasks
also move onto the nearest rigid body and close the gripper. Clipping is not
asserted here; the saved frames are for a visual check.
"""
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input"), str(ROOT / "scripts")]
from check_switch_view import head_view, link, load_picture, step_hz
from robodojo_vr.mapping import compose, pose
from robodojo_vr.operator import command
from robodojo_vr.viewport import picture_difference
from robodojo_vr_input.bridge import run_source
from robodojo_vr_input.sources import MockSource

SCALE = 0.7
CFG = json.loads((ROOT / "config/vr.json").read_text())
TCP_OFFSET = CFG["link6_to_tcp"]
# name, seed, close the gripper on the nearest rigid body
TASKS = (
    ("stack_bowls", 100, False),
    ("pack_objects_into_box", 0, True),
    ("push_T", 0, False),
    ("stack_blocks", 0, True),
    ("pour_by_language", 0, False),
)


def checked(port, name, timeout=120, **fields):
    value = command("127.0.0.1", port, name, timeout=timeout, fields=fields or None)
    if not value.get("ok"):
        raise RuntimeError("%s: %s" % (name, value))
    return value


def tcp_from_link(wrist):
    return compose(pose(wrist), pose(TCP_OFFSET))[:3].tolist()


def env_to_vr(delta):
    return [delta[0] / SCALE, delta[2] / SCALE, -delta[1] / SCALE]


class SceneSource(MockSource):
    def __init__(self):
        super().__init__()
        self.release_until = float("inf")
        self.generation = 1
        self.travel = [0.0, 0.0, 0.0]
        self.trigger = 0.0

    def snapshot(self):
        result = super().snapshot()
        result["connection_generation"] = self.generation
        gripped = time.monotonic() >= self.release_until
        for side, sign in (("left", -1.0), ("right", 1.0)):
            hand = result[side]
            hand["grip"] = 1.0 if gripped else 0.0
            hand["trigger"] = 0.0
            hand["pose"][0] = sign * 0.2
            hand["pose"][1] = 1.0
            hand["pose"][2] = 0.15
        result["right"]["pose"][0] += self.travel[0]
        result["right"]["pose"][1] += self.travel[1]
        result["right"]["pose"][2] += self.travel[2]
        result["right"]["trigger"] = self.trigger
        return result

    def reanchor(self):
        self.travel = [0.0, 0.0, 0.0]
        self.trigger = 0.0
        self.release_until = time.monotonic() + 0.8


def settle_picture(picture, timeout=8):
    before = head_view(load_picture(picture))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.6)
        nxt = head_view(load_picture(picture))
        change = picture_difference(before, nxt).get("changed_fraction") or 1
        before = nxt
        if change < 0.02:
            return before
    return before


def engage(port, source):
    source.reanchor()
    status = checked(port, "status")
    if status.get("phase") != "running":
        checked(port, "resume")
    time.sleep(1.0)
    source.release_until = 0.0
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        status = checked(port, "status")
        clutch = ((status.get("controller") or {}).get("right") or {}).get("clutch")
        if status.get("phase") == "running" and clutch in ("engaged", "anchored"):
            return status
        time.sleep(0.3)
    raise RuntimeError("clutch did not engage: %s" % status.get("phase"))


def wait_follow(port, source, picture, before_status, before_image, timeout):
    started = time.monotonic()
    before_mtime = Path(picture).stat().st_mtime
    last = before_status
    diff = {}
    while time.monotonic() - started < timeout:
        source.travel[0] = min(0.28, (time.monotonic() - started) * 0.04)
        time.sleep(0.45)
        last = checked(port, "status")
        if last.get("phase") != "running":
            continue
        if Path(picture).stat().st_mtime <= before_mtime:
            continue
        after = head_view(load_picture(picture))
        diff = picture_difference(before_image, after)
        moved = math.dist(link(before_status), link(last))
        if moved >= 0.05 and (diff.get("changed_fraction") or 0) >= 0.008:
            return last, moved, diff
        before_mtime = Path(picture).stat().st_mtime
    moved = math.dist(link(before_status), link(last))
    raise AssertionError("picture did not follow: moved=%.3f diff=%s phase=%s" % (
        moved, diff.get("changed_fraction"), last.get("phase")))


def nearest_rigid(status):
    wrist = ((status.get("actual") or {}).get("right") or {}).get("link6")
    if not wrist:
        raise RuntimeError("no right wrist")
    origin = tcp_from_link(wrist)
    found = []
    for row in status.get("scene_poses") or []:
        if row.get("kind") != "Rigid":
            continue
        pos = row.get("pos") or []
        if len(pos) < 3:
            continue
        found.append((math.dist(origin, pos), row.get("name"), pos))
    if not found:
        raise RuntimeError("no rigid object to grasp")
    found.sort()
    return found[0][1], found[0][2], origin


def approach(port, source, goal):
    for _ in range(24):
        status = checked(port, "status")
        wrist = ((status.get("actual") or {}).get("right") or {}).get("link6")
        if not wrist:
            break
        tcp = tcp_from_link(wrist)
        error = [goal[i] - tcp[i] for i in range(3)]
        if max(abs(v) for v in error) < 0.012:
            return status, error
        correction = env_to_vr(error)
        source.travel = [source.travel[i] + 0.55 * correction[i] for i in range(3)]
        time.sleep(0.35)
    status = checked(port, "status")
    wrist = ((status.get("actual") or {}).get("right") or {}).get("link6") or [0, 0, 0, 1, 0, 0, 0]
    tcp = tcp_from_link(wrist)
    return status, [goal[i] - tcp[i] for i in range(3)]


def grasp(port, source, picture, shots, label):
    status = engage(port, source)
    name, pos, _origin = nearest_rigid(status)
    goal = [pos[0], pos[1], pos[2] + 0.02]
    status, error = approach(port, source, goal)
    source.trigger = 1.0
    time.sleep(2.2)
    closed = checked(port, "status")
    fingers = ((closed.get("actual") or {}).get("right") or {}).get("fingers") or []
    dest = shots / ("%s-grasp.png" % label)
    shutil.copyfile(picture, dest)
    mean = None
    if len(fingers) >= 2:
        mean = 0.5 * (fingers[0] + fingers[1])
    return {
        "object": name,
        "object_pos": [round(v, 4) for v in pos],
        "approach_error_m": [round(v, 4) for v in error],
        "fingers_m": [round(v, 4) for v in fingers[:2]],
        "jaw_mean_m": None if mean is None else round(mean, 4),
        "closed_on_object": mean is not None and 0.004 < mean <= 0.036,
        "picture": str(dest),
    }


def switch_to(port, source, task, seed):
    checked(port, "pause")
    checked(port, "discard")
    source.generation += 1
    source.reanchor()
    selected = checked(port, "select", timeout=180, task=task, seed=seed, layout=0)
    status = checked(port, "status")
    if status.get("task") != task:
        raise AssertionError("switch stayed on %s" % status.get("task"))
    if status.get("viewport_camera_valid") is not True:
        raise AssertionError("viewport died after %s" % task)
    return selected, status


def run_task(port, source, picture, shots, task, seed, do_grasp, first):
    if not first:
        switch_to(port, source, task, seed)
    before = engage(port, source)
    before_image = settle_picture(picture)
    moved_status, moved, diff = wait_follow(port, source, picture, before, before_image, 25)
    row = {
        "task": task,
        "seed": seed,
        "moved_m": round(moved, 4),
        "changed_fraction": diff.get("changed_fraction"),
        "step_hz": round(step_hz(moved_status), 2),
        "wall_control_hz": (moved_status.get("timing") or {}).get("wall_control_hz"),
        "stage_ms": (moved_status.get("timing") or {}).get("stage_recent_mean_ms"),
        "viewport_camera_valid": moved_status.get("viewport_camera_valid"),
    }
    if do_grasp:
        checked(port, "pause")
        source.generation += 1
        row["grasp"] = grasp(port, source, picture, shots, task)
    return row


def main():
    port = 60063
    picture = ROOT / "output" / "vr_multiscene_20261027" / "view-live.png"
    shots = ROOT / "reports" / "vr-multiscene"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = SceneSource()
    outcome = {}

    def forward():
        outcome["input"] = run_source(source, port=port, stop=stop, logger=lambda *a, **k: None)

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    report = {"passed": False, "tasks": []}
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
        for index, (task, seed, do_grasp) in enumerate(TASKS):
            print("task %s grasp=%s" % (task, do_grasp), flush=True)
            row = run_task(port, source, picture, shots, task, seed, do_grasp, index == 0)
            report["tasks"].append(row)
            print(json.dumps(row), flush=True)
            if (row.get("changed_fraction") or 0) < 0.008 or row["moved_m"] < 0.05:
                raise AssertionError("%s picture froze" % task)
            if row["step_hz"] < 8:
                raise AssertionError("%s step rate %.2f Hz" % (task, row["step_hz"]))
        report["passed"] = all(
            (row.get("grasp") or {}).get("closed_on_object", True) for row in report["tasks"])
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        thread.join(timeout=5)
        (shots / "multi-scene.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
