"""One live pass for buttons, rate, switches, gripper, and a grasp picture.

Clipping between the jaws and the object, and between objects, is not asserted.
The saved frames are the visual check.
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

RUN = "vr_full1_20261028"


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


def wait_until(port, predicate, timeout, what):
    """Poll the log, not status. A status call during reset fills the operator queue."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(None):
            return checked(port, "status", timeout=60)
        time.sleep(0.4)
    raise AssertionError(what)


def log_count(needle):
    path = ROOT / "output" / (RUN + ".log")
    if not path.exists():
        return 0
    return path.read_text(errors="ignore").count(needle)


def jaws(status):
    fingers = ((status.get("actual") or {}).get("right") or {}).get("fingers") or []
    if len(fingers) < 2:
        return None, None
    return 0.5 * (fingers[0] + fingers[1]), abs(fingers[0] - fingers[1])


def wait_new_picture(picture, before, timeout=8):
    deadline = time.monotonic() + timeout
    image = before
    while time.monotonic() < deadline:
        time.sleep(0.4)
        image = head_view(load_picture(picture))
        change = picture_difference(before, image).get("changed_fraction") or 0
        if change >= 0.02:
            return image
    return image


def grasp(port, source, picture, shots, z_offset=0.025):
    status = engage(port, source)
    name, pos, _origin = nearest_rigid(status)
    goal = [pos[0], pos[1], pos[2] + z_offset]
    for _ in range(80):
        status = checked(port, "status")
        wrist = ((status.get("actual") or {}).get("right") or {}).get("link6")
        if not wrist:
            break
        tcp = tcp_from_link(wrist)
        error = [goal[i] - tcp[i] for i in range(3)]
        if max(abs(value) for value in error) < 0.018:
            break
        step = [max(-0.008, min(0.008, value)) for value in error]
        delta = env_to_vr(step)
        source.travel = [source.travel[i] + delta[i] for i in range(3)]
        time.sleep(0.28)
    source.trigger = 0.0
    time.sleep(0.4)
    source.trigger = 1.0
    means, gaps, flips, prev, series = [], [], 0, None, []
    opened = None
    end = time.monotonic() + 2.4
    while time.monotonic() < end:
        status = checked(port, "status")
        mean, gap = jaws(status)
        fingers = ((status.get("actual") or {}).get("right") or {}).get("fingers") or []
        if mean is not None:
            means.append(mean)
            gaps.append(gap)
            series.append([round(fingers[0], 4), round(fingers[1], 4)])
            if opened is None and mean <= 0.02:
                opened = round(time.monotonic() - (end - 2.4), 3)
            sign = fingers[0] - fingers[1]
            if prev is not None and sign * prev < 0 and abs(sign) > 0.002:
                flips += 1
            prev = sign
        time.sleep(0.2)
    time.sleep(0.4)
    dest = shots / "grasp.png"
    shutil.copyfile(picture, dest)
    floor = None if not means else min(means)
    tail = gaps[-4:] if len(gaps) >= 4 else gaps
    settled = None if not tail else max(tail)
    return {
        "object": name,
        "means_min_m": None if floor is None else round(floor, 4),
        "gaps_max_m": None if settled is None else round(settled, 4),
        "stroke_gap_max_m": None if not gaps else round(max(gaps), 4),
        "close_s": opened,
        "flips": flips,
        "fingers": series,
        "closed_on_object": bool(means) and 0.004 < min(means) <= 0.036,
        "picture": str(dest),
    }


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


def main():
    port = 60063
    picture = ROOT / "output" / RUN / "view-live.png"
    shots = ROOT / "reports" / "vr-fulloop"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = ButtonSource()

    def forward():
        run_source(source, port=port, stop=stop, logger=lambda *a, **k: None)

    threading.Thread(target=forward, daemon=True).start()
    report = {"passed": False, "buttons": {}, "motion": {}, "switches": [], "gripper": {}, "clipping": {}, "problems": []}
    try:
        deadline = time.monotonic() + 600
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
        started = wait_until(port, lambda _row: log_count('"command": "toggle_pause"') >= 1, 8, "menu resume")
        report["buttons"]["menu_resume"] = started.get("phase") == "running"
        if started.get("phase") != "running":
            report["problems"].append("menu did not start: %s" % started.get("phase"))
        bowls = follow(port, source, picture)
        report["motion"]["stack_bowls"] = bowls
        if bowls["moved_m"] < 0.05 or (bowls["changed_fraction"] or 0) < 0.008:
            report["problems"].append("stack_bowls motion: %s" % bowls)
        if bowls["step_hz"] < 16:
            report["problems"].append("stack_bowls rate: %s" % bowls["step_hz"])
        extended = head_view(load_picture(picture))
        Image.fromarray(np.asarray(extended)).save(shots / "extended.png")
        homes = log_count('"command": "return_home_right", "ok": true')
        source.tap("right", "axis_click")
        wait_until(
            port,
            lambda _row: log_count('"command": "return_home_right", "ok": true') > homes,
            8,
            "stick home",
        )
        report["buttons"]["return_home_right"] = True
        homes_left = log_count('"command": "return_home_left", "ok": true')
        source.tap("left", "axis_click")
        wait_until(
            port,
            lambda _row: log_count('"command": "return_home_left", "ok": true') > homes_left,
            12,
            "left stick home",
        )
        report["buttons"]["return_home_left"] = True
        pauses = log_count('"reason": "operator_paused"')
        source.tap("left", "menu")
        paused = wait_until(port, lambda _row: log_count('"reason": "operator_paused"') > pauses, 8, "menu pause")
        report["buttons"]["menu_pause"] = paused.get("phase") == "paused"
        if paused.get("phase") != "paused":
            report["problems"].append("menu did not pause: %s" % paused.get("phase"))
        discards = log_count('"event": "operator_result", "command": "discard"')
        source.double("right", "secondary")
        wait_until(
            port,
            lambda _row: log_count('"event": "operator_result", "command": "discard"') > discards,
            8,
            "discard",
        )
        report["buttons"]["discard"] = True
        resets = log_count('"event": "layout_reset"')
        source.double("left", "secondary")
        wait_until(port, lambda row: log_count('"event": "layout_reset"') > resets, 20, "reset")
        time.sleep(1.0)
        reset = checked(port, "status")
        reset_image = head_view(load_picture(picture))
        Image.fromarray(np.asarray(reset_image)).save(shots / "after-reset.png")
        home_gap = math.dist(link(started), link(reset))
        changed = picture_difference(extended, reset_image).get("changed_fraction") or 0
        report["buttons"]["reset"] = {
            "ok": True,
            "home_gap_m": round(home_gap, 4),
            "changed_fraction": changed,
        }
        if home_gap > 0.05 or changed < 0.02:
            report["buttons"]["reset"]["ok"] = False
            report["problems"].append("reset: %s" % report["buttons"]["reset"])
        layout_before = reset.get("layout")
        nexts = log_count('"command": "next"')
        source.double("left", "primary")
        nxt = wait_until(port, lambda _row: log_count('"command": "next"') > nexts, 600, "next layout")
        report["buttons"]["next_layout"] = {
            "from": layout_before,
            "to": nxt.get("layout"),
            "viewport": nxt.get("viewport_camera_valid"),
        }
        if nxt.get("layout") == layout_before or nxt.get("viewport_camera_valid") is not True:
            report["problems"].append("layout switch: %s" % report["buttons"]["next_layout"])
        source.release_until = time.monotonic() + 0.8
        checked(port, "resume")
        time.sleep(1.0)
        source.release_until = 0.0
        layout_motion = follow(port, source, picture)
        report["switches"].append({"kind": "layout", **layout_motion})
        if layout_motion["moved_m"] < 0.05 or (layout_motion["changed_fraction"] or 0) < 0.008:
            report["problems"].append("layout picture froze: %s" % layout_motion)
        for task in ("pack_objects_into_box", "push_T", "hang_mugs"):
            checked(port, "pause")
            checked(port, "discard")
            source.generation += 1
            source.reanchor()
            checked(port, "select", timeout=600, task=task, seed=0, layout=0)
            row = follow(port, source, picture)
            row["kind"] = "task"
            report["switches"].append(row)
            minimum = 16 if task == "hang_mugs" else 10
            if row["moved_m"] < 0.05 or (row["changed_fraction"] or 0) < 0.008 or row["step_hz"] < minimum:
                report["problems"].append("%s switch: %s" % (task, row))
            Image.fromarray(np.asarray(head_view(load_picture(picture)))).save(shots / ("%s.png" % task))
        checked(port, "pause")
        checked(port, "discard")
        source.generation += 1
        source.reanchor()
        checked(port, "select", timeout=600, task="stack_blocks", seed=0, layout=0)
        rest = wait_new_picture(picture, head_view(load_picture(picture)))
        Image.fromarray(np.asarray(rest)).save(shots / "blocks-rest.png")
        report["gripper"] = grasp(port, source, picture, shots)
        grip_ok = report["gripper"]["closed_on_object"] and (report["gripper"]["gaps_max_m"] or 1) <= 0.008
        if not grip_ok:
            source.trigger = 0.0
            source.reanchor()
            time.sleep(1.0)
            report["gripper_first"] = report["gripper"]
            report["gripper"] = grasp(port, source, picture, shots, z_offset=0.012)
        grip = report["gripper"]
        if not grip["closed_on_object"]:
            report["problems"].append("jaws did not close on the block: %s" % grip)
        if grip["gaps_max_m"] is not None and grip["gaps_max_m"] > 0.008:
            report["problems"].append("jaws sprang apart: %s" % grip)
        if grip["flips"] > 1:
            report["problems"].append("jaws swapped: %s" % grip)
        frames = 0
        for _ in range(15):
            frames = checked(port, "status").get("frames") or 0
            if frames >= 30:
                break
            time.sleep(0.4)
        report["buttons"]["frames_before_save"] = frames
        if frames < 30:
            report["problems"].append("save needs 30 frames, have %s" % frames)
        saves = log_count('"command": "save", "ok": true, "saved": true')
        source.trigger = 0.0
        source.double("right", "primary")
        saved = wait_until(
            port,
            lambda _row: log_count('"command": "save", "ok": true, "saved": true') > saves,
            90,
            "save",
        )
        report["buttons"]["save"] = {
            "ok": True,
            "saved_total": saved.get("saved_total"),
            "phase_after": saved.get("phase"),
        }
        if not saved.get("saved_total") or saved.get("phase") != "paused":
            report["buttons"]["save"]["ok"] = False
            report["problems"].append("save: %s" % report["buttons"]["save"])
        text = (ROOT / "output" / (RUN + ".log")).read_text(errors="ignore")
        report["log"] = {
            "malloc": text.count("malloc(): unaligned tcache chunk detected"),
            "invalid_physx": text.count("Invalid PhysX transform"),
            "unstable_error": text.count("UnStableError"),
            "scene_reset_after_unstable": text.count("scene_reset_after_unstable"),
            "scene_settle_stable": text.count("scene_settle_stable"),
        }
        if report["log"]["malloc"] or report["log"]["invalid_physx"] or report["log"]["unstable_error"]:
            report["problems"].append("log: %s" % report["log"])
        report["clipping"] = {
            "method": "visual",
            "grasp_picture": str(shots / "grasp.png"),
            "rest_picture": str(shots / "blocks-rest.png"),
            "automated_penetration": False,
        }
        report["passed"] = not report["problems"]
    except Exception as exc:
        report["problems"].append("%s: %s" % (type(exc).__name__, exc))
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        (shots / "operator-loop.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
