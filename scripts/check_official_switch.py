"""Switch a layout and a task on the official settle path, then move the arm.

An unstable layout is reset inside the simulator. The command has to return.
The log must not show a heap abort or an invalid PhysX transform.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input"), str(ROOT / "scripts")]
from check_align_pass import ButtonSource
from check_multi_scene import engage, wait_follow
from check_switch_view import head_view, load_picture, step_hz
from robodojo_vr.operator import command
from robodojo_vr_input.bridge import run_source

RUN = "vr_switch1_20261028"


def checked(port, name, timeout=180, **fields):
    value = command("127.0.0.1", port, name, timeout=timeout, fields=fields or None)
    if not value.get("ok"):
        raise RuntimeError("%s: %s" % (name, value))
    return value


def log_text():
    path = ROOT / "output" / (RUN + ".log")
    return path.read_text(errors="ignore") if path.exists() else ""


def log_count(needle):
    return log_text().count(needle)


def wait_until(port, predicate, timeout, what):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return checked(port, "status", timeout=60)
        time.sleep(0.4)
    raise AssertionError(what)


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
        "viewport": moved.get("viewport_camera_valid"),
    }


def main():
    port = 60063
    picture = ROOT / "output" / RUN / "view-live.png"
    shots = ROOT / "reports" / "vr-switch"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = ButtonSource()
    threading.Thread(
        target=lambda: run_source(source, port=port, stop=stop, logger=lambda *a, **k: None),
        daemon=True,
    ).start()
    report = {"passed": False, "motion": [], "switches": [], "problems": []}
    try:
        deadline = time.monotonic() + 600
        while True:
            try:
                status = checked(port, "status", timeout=30)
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
        started = wait_until(port, lambda: log_count('"command": "toggle_pause"') >= 1, 20, "menu resume")
        if started.get("phase") != "running":
            report["problems"].append("menu did not resume: %s" % started.get("phase"))
        first = follow(port, source, picture)
        report["motion"].append(first)
        Image.fromarray(np.asarray(head_view(load_picture(picture)))).save(shots / "stack_bowls.png")
        if first["moved_m"] < 0.05 or (first["changed_fraction"] or 0) < 0.008 or first.get("viewport") is False:
            report["problems"].append("initial teleop: %s" % first)

        source.tap("left", "menu")
        wait_until(port, lambda: log_count('"reason": "operator_paused"') >= 1, 20, "pause")
        discards = log_count('"command": "discard"')
        source.double("right", "secondary")
        wait_until(port, lambda: log_count('"command": "discard"') > discards, 20, "discard")

        layout_before = checked(port, "status").get("layout")
        nexts = log_count('"command": "next"')
        source.double("left", "primary")
        nxt = wait_until(port, lambda: log_count('"command": "next"') > nexts, 600, "next layout")
        report["switches"].append({
            "kind": "layout",
            "from": layout_before,
            "to": nxt.get("layout"),
            "viewport": nxt.get("viewport_camera_valid"),
            "phase": nxt.get("phase"),
        })
        if nxt.get("layout") == layout_before or nxt.get("viewport_camera_valid") is not True:
            report["problems"].append("layout switch: %s" % report["switches"][-1])

        source.tap("left", "menu")
        wait_until(port, lambda: log_count('"reason": "operator_resumed"') >= 2, 20, "resume after layout")
        second = follow(port, source, picture)
        report["motion"].append(second)
        if second["moved_m"] < 0.05 or (second["changed_fraction"] or 0) < 0.008:
            report["problems"].append("teleop after layout: %s" % second)

        source.tap("left", "menu")
        wait_until(port, lambda: log_count('"reason": "operator_paused"') >= 2, 20, "pause before task")
        discards = log_count('"command": "discard"')
        source.double("right", "secondary")
        wait_until(port, lambda: log_count('"command": "discard"') > discards, 20, "discard before task")
        selected = checked(port, "select", timeout=600, task="push_T", seed=0, layout=0)
        report["switches"].append({
            "kind": "task",
            "task": selected.get("task"),
            "layout": selected.get("layout"),
            "viewport": selected.get("viewport_camera_valid"),
            "phase": selected.get("phase"),
        })
        if selected.get("task") != "push_T" or selected.get("viewport_camera_valid") is False:
            report["problems"].append("task switch: %s" % report["switches"][-1])
        source.generation += 1
        source.reanchor()
        source.tap("left", "menu")
        wait_until(port, lambda: log_count('"reason": "operator_resumed"') >= 3, 20, "resume after task")
        third = follow(port, source, picture)
        report["motion"].append(third)
        Image.fromarray(np.asarray(head_view(load_picture(picture)))).save(shots / "push_T.png")
        if third["moved_m"] < 0.05 or (third["changed_fraction"] or 0) < 0.008 or third.get("task") != "push_T":
            report["problems"].append("teleop after task: %s" % third)

        text = log_text()
        report["log"] = {
            "malloc": text.count("malloc(): unaligned tcache chunk detected"),
            "invalid_physx": text.count("Invalid PhysX transform"),
            "unstable_error": text.count("UnStableError"),
            "scene_reset_after_unstable": text.count("scene_reset_after_unstable"),
            "scene_settle_stable": text.count("scene_settle_stable"),
            "ConvexDecompositionTask": text.count("ConvexDecompositionTask"),
        }
        if report["log"]["malloc"] or report["log"]["invalid_physx"] or report["log"]["unstable_error"]:
            report["problems"].append("log: %s" % report["log"])
        report["passed"] = not report["problems"]
    except Exception as exc:
        report["problems"].append("%s: %s" % (type(exc).__name__, exc))
        text = log_text()
        report["log"] = {
            "malloc": text.count("malloc(): unaligned tcache chunk detected"),
            "invalid_physx": text.count("Invalid PhysX transform"),
            "unstable_error": text.count("UnStableError"),
            "scene_reset_after_unstable": text.count("scene_reset_after_unstable"),
            "scene_settle_stable": text.count("scene_settle_stable"),
        }
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        (shots / "switch.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
