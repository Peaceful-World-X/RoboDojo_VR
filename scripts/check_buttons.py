"""Press every mapped controller button once and record the operator result.

Left menu resumes and pauses. Left stick returns the left arm, right stick
the right arm. Left Y double-click resets the layout, left X changes layout.
Right B discards, right A saves. A single face-button press does not fire.
"""
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input"), str(ROOT / "scripts")]
from check_align_pass import ButtonSource
from check_switch_view import head_view, link, load_picture
from robodojo_vr.operator import command
from robodojo_vr.viewport import picture_difference
from robodojo_vr_input.bridge import run_source

RUN = "vr_buttons2_20261028"


def checked(port, name, timeout=120, **fields):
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


def main():
    port = 60063
    picture = ROOT / "output" / RUN / "view-live.png"
    shots = ROOT / "reports" / "vr-buttons"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = ButtonSource()
    threading.Thread(
        target=lambda: run_source(source, port=port, stop=stop, logger=lambda *a, **k: None),
        daemon=True,
    ).start()
    report = {"passed": False, "buttons": {}, "problems": []}
    try:
        deadline = time.monotonic() + 240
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
        started = wait_until(port, lambda: log_count('"command": "toggle_pause"') >= 1, 12, "menu resume")
        report["buttons"]["menu_resume"] = {"phase": started.get("phase")}
        if started.get("phase") != "running":
            report["problems"].append("menu did not resume: %s" % started.get("phase"))

        homes_right = log_count('"command": "return_home_right", "ok": true')
        source.tap("right", "axis_click")
        wait_until(
            port,
            lambda: log_count('"command": "return_home_right", "ok": true') > homes_right,
            12,
            "right stick",
        )
        report["buttons"]["return_home_right"] = True

        homes_left = log_count('"command": "return_home_left", "ok": true')
        source.tap("left", "axis_click")
        wait_until(
            port,
            lambda: log_count('"command": "return_home_left", "ok": true') > homes_left,
            12,
            "left stick",
        )
        report["buttons"]["return_home_left"] = True

        source.travel = [0.12, 0.0, 0.05]
        time.sleep(2.2)
        away = checked(port, "status")
        away_image = head_view(load_picture(picture))
        Image.fromarray(np.asarray(away_image)).save(shots / "away.png")

        pauses = log_count('"reason": "operator_paused"')
        source.tap("left", "menu")
        paused = wait_until(port, lambda: log_count('"reason": "operator_paused"') > pauses, 12, "menu pause")
        report["buttons"]["menu_pause"] = {"phase": paused.get("phase")}
        if paused.get("phase") != "paused":
            report["problems"].append("menu did not pause: %s" % paused.get("phase"))

        discards = log_count('"event": "operator_result", "command": "discard"')
        source.tap("right", "secondary")
        time.sleep(0.7)
        report["buttons"]["single_b_ignored"] = log_count(
            '"event": "operator_result", "command": "discard"') == discards
        if not report["buttons"]["single_b_ignored"]:
            report["problems"].append("a single B press discarded")

        source.double("right", "secondary")
        discarded = wait_until(
            port,
            lambda: log_count('"event": "operator_result", "command": "discard"') > discards,
            12,
            "discard",
        )
        report["buttons"]["discard"] = {"discarded": True, "phase": discarded.get("phase")}

        resets = log_count('"event": "layout_reset"')
        source.double("left", "secondary")
        wait_until(port, lambda: log_count('"event": "layout_reset"') > resets, 30, "reset")
        time.sleep(0.8)
        reset = checked(port, "status")
        reset_image = head_view(load_picture(picture))
        Image.fromarray(np.asarray(reset_image)).save(shots / "after-reset.png")
        home_gap = math.dist(link(away), link(reset))
        changed = picture_difference(away_image, reset_image).get("changed_fraction") or 0
        report["buttons"]["reset"] = {
            "home_gap_m": round(home_gap, 4),
            "changed_fraction": round(changed, 4),
            "viewport": reset.get("viewport_camera_valid"),
        }
        if home_gap > 0.05 or changed < 0.02 or reset.get("viewport_camera_valid") is not True:
            report["problems"].append("reset: %s" % report["buttons"]["reset"])

        layout_before = reset.get("layout")
        nexts = log_count('"command": "next"')
        source.double("left", "primary")
        nxt = wait_until(port, lambda: log_count('"command": "next"') > nexts, 180, "next layout")
        report["buttons"]["next_layout"] = {
            "from": layout_before,
            "to": nxt.get("layout"),
            "viewport": nxt.get("viewport_camera_valid"),
        }
        if nxt.get("layout") == layout_before or nxt.get("viewport_camera_valid") is not True:
            report["problems"].append("layout switch: %s" % report["buttons"]["next_layout"])

        source.tap("left", "menu")
        resumed = wait_until(port, lambda: log_count('"command": "toggle_pause"') >= 2, 12, "menu resume again")
        if resumed.get("phase") != "running":
            report["problems"].append("menu did not resume after layout: %s" % resumed.get("phase"))
        frames = 0
        for _ in range(20):
            time.sleep(0.5)
            frames = checked(port, "status").get("frames") or 0
            if frames >= 30:
                break
        report["buttons"]["frames_before_save"] = frames
        if frames < 30:
            report["problems"].append("save needs 30 frames, have %s" % frames)

        saves = log_count('"command": "save", "ok": true, "saved": true')
        saved_before = resumed.get("saved_total") or 0
        source.double("right", "primary")
        saved = wait_until(
            port,
            lambda: log_count('"command": "save", "ok": true, "saved": true') > saves,
            90,
            "save",
        )
        report["buttons"]["save"] = {
            "saved_total": saved.get("saved_total"),
            "phase": saved.get("phase"),
            "reason": saved.get("reason"),
        }
        if not saved.get("saved_total") or saved.get("saved_total") <= saved_before:
            report["problems"].append("save: %s" % report["buttons"]["save"])
        if saved.get("phase") != "paused" or saved.get("reason") != "operator_resume_required":
            report["problems"].append("save left phase %s %s" % (saved.get("phase"), saved.get("reason")))

        report["passed"] = not report["problems"]
    except Exception as exc:
        report["problems"].append("%s: %s" % (type(exc).__name__, exc))
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        (shots / "buttons.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
