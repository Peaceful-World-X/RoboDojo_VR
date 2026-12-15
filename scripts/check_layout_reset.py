"""Double-tap reset must put the picture back, then teleop and a grasp still work.

The headset is not required. The check moves the arm, sends reset, and fails if
the head view stays on the extended pose. It then moves again and closes on a
block. Clipping is judged from the saved grasp frame, not from this assertion.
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
from check_multi_scene import SceneSource, approach, checked, engage, nearest_rigid, tcp_from_link, wait_follow
from check_switch_view import head_view, link, load_picture, step_hz
from robodojo_vr.operator import command
from robodojo_vr.viewport import picture_difference
from robodojo_vr_input.bridge import run_source


def main():
    port = 60063
    picture = ROOT / "output" / "vr_yreset2_20261027" / "view-live.png"
    shots = ROOT / "reports" / "vr-yreset2"
    shots.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    source = SceneSource()

    def forward():
        run_source(source, port=port, stop=stop, logger=lambda *a, **k: None)

    threading.Thread(target=forward, daemon=True).start()
    report = {"passed": False}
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
        before = engage(port, source)
        home = link(before)
        image_home = head_view(load_picture(picture))
        moved, distance, diff = wait_follow(port, source, picture, before, image_home, 25)
        extended = head_view(load_picture(picture))
        extended_link = link(moved)
        rate = step_hz(moved)
        report["before_reset"] = {
            "moved_m": round(distance, 4),
            "changed_fraction": diff.get("changed_fraction"),
            "step_hz": round(rate, 2),
            "stage_ms": (moved.get("timing") or {}).get("stage_recent_mean_ms"),
        }
        if distance < 0.05 or (diff.get("changed_fraction") or 0) < 0.008 or rate < 14:
            raise AssertionError("teleop before reset did not meet the smoothness bar: %s" % report["before_reset"])
        checked(port, "pause")
        checked(port, "discard")
        checked(port, "reset", timeout=120)
        time.sleep(1.2)
        reset = checked(port, "status")
        reset_image = head_view(load_picture(picture))
        back = picture_difference(extended, reset_image)
        home_gap = math.dist(home, link(reset))
        report["reset"] = {
            "moved_back_m": round(math.dist(extended_link, link(reset)), 4),
            "home_gap_m": round(home_gap, 4),
            "changed_fraction": back.get("changed_fraction"),
            "phase": reset.get("phase"),
        }
        from PIL import Image
        Image.fromarray(np.asarray(extended)).save(shots / "extended.png")
        Image.fromarray(np.asarray(reset_image)).save(shots / "after-reset.png")
        if home_gap > 0.05:
            raise AssertionError("reset left the wrist away from home: %s" % report["reset"])
        if (back.get("changed_fraction") or 0) < 0.02:
            raise AssertionError("reset left the picture on the extended pose: %s" % report["reset"])
        again_status = engage(port, source)
        again_image = head_view(load_picture(picture))
        again, again_distance, again_diff = wait_follow(port, source, picture, again_status, again_image, 25)
        again_rate = step_hz(again)
        report["after_reset"] = {
            "moved_m": round(again_distance, 4),
            "changed_fraction": again_diff.get("changed_fraction"),
            "step_hz": round(again_rate, 2),
            "stage_ms": (again.get("timing") or {}).get("stage_recent_mean_ms"),
        }
        if again_distance < 0.05 or (again_diff.get("changed_fraction") or 0) < 0.008 or again_rate < 14:
            raise AssertionError("teleop after reset is not smooth: %s" % report["after_reset"])
        checked(port, "pause")
        checked(port, "discard")
        source.generation += 1
        source.reanchor()
        checked(port, "select", timeout=180, task="stack_blocks", seed=0, layout=0)
        status = engage(port, source)
        name, pos, _origin = nearest_rigid(status)
        goal = [pos[0], pos[1], pos[2] + 0.03]
        # Small env steps. A single jump makes contact-follow cancel the descent.
        for _ in range(70):
            status = checked(port, "status")
            wrist = ((status.get("actual") or {}).get("right") or {}).get("link6")
            if not wrist:
                break
            tcp = tcp_from_link(wrist)
            error = [goal[i] - tcp[i] for i in range(3)]
            if max(abs(v) for v in error) < 0.02:
                break
            from check_multi_scene import env_to_vr
            step = [max(-0.008, min(0.008, v)) for v in error]
            delta = env_to_vr(step)
            source.travel = [source.travel[i] + delta[i] for i in range(3)]
            time.sleep(0.3)
        source.trigger = 1.0
        time.sleep(2.2)
        closed = checked(port, "status")
        fingers = ((closed.get("actual") or {}).get("right") or {}).get("fingers") or []
        mean = 0.5 * (fingers[0] + fingers[1]) if len(fingers) >= 2 else None
        shutil.copyfile(picture, shots / "grasp.png")
        report["grasp"] = {
            "object": name,
            "fingers_m": [round(v, 4) for v in fingers[:2]],
            "jaw_mean_m": None if mean is None else round(mean, 4),
            "closed_on_object": mean is not None and 0.004 < mean <= 0.036,
        }
        if not report["grasp"]["closed_on_object"]:
            raise AssertionError("gripper did not close on the block: %s" % report["grasp"])
        checked(port, "pause")
        checked(port, "discard")
        source.generation += 1
        source.reanchor()
        checked(port, "select", timeout=180, task="hang_mugs", seed=0, layout=0)
        hung = engage(port, source)
        hung_image = head_view(load_picture(picture))
        hung_moved, hung_distance, hung_diff = wait_follow(port, source, picture, hung, hung_image, 25)
        hung_rate = step_hz(hung_moved)
        report["hang_mugs"] = {
            "moved_m": round(hung_distance, 4),
            "changed_fraction": hung_diff.get("changed_fraction"),
            "step_hz": round(hung_rate, 2),
            "stage_ms": (hung_moved.get("timing") or {}).get("stage_recent_mean_ms"),
        }
        if hung_distance < 0.05 or (hung_diff.get("changed_fraction") or 0) < 0.008:
            raise AssertionError("hang_mugs picture froze: %s" % report["hang_mugs"])
        if hung_rate < 10:
            raise AssertionError("hang_mugs still stepped: %s" % report["hang_mugs"])
        report["passed"] = True
    finally:
        try:
            command("127.0.0.1", port, "quit", timeout=30)
        except Exception:
            pass
        stop.set()
        (shots / "yreset.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
