"""Live check that the right arm does not fold backward.

Engages both hands, moves the right hand, returns only the left arm, and
fails if the right wrist is driven behind the base or a joint leaves one turn.
Run against a simulator that has already loaded the change. Stop the real
input bridge first so this mock is the only client on port 60063.
"""
import copy
import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input")]
from robodojo_vr.operator import command
from robodojo_vr_input.bridge import run_source
from robodojo_vr_input.sources import MockSource


class ReachSource(MockSource):
    def __init__(self):
        super().__init__()
        self.connected = True
        self.generation = 1
        self.engage_at = time.monotonic() + 0.6

    def snapshot(self):
        result = super().snapshot()
        result["connected"] = self.connected
        result["connection_generation"] = self.generation
        elapsed = max(0.0, time.monotonic() - self.engage_at)
        moving = elapsed > 0.5
        # vr_to_env is +90 deg about X, so negative controller Z is forward
        # on the table, toward less-negative world Y.
        travel = min(max(elapsed - 0.5, 0.0), 5.0) / 5.0
        for side in ("left", "right"):
            result[side]["grip"] = 0.0 if time.monotonic() < self.engage_at else 1.0
            result[side]["trigger"] = 0.05
            result[side]["pose"][1] = 1.0
            result[side]["pose"][2] = 0.0
        if moving:
            result["right"]["pose"][2] = -0.22 * travel
        return result


def checked(port, name, timeout=30):
    value = command("127.0.0.1", port, name, timeout=timeout)
    if not value.get("ok"):
        raise RuntimeError(f"{name}: {value}")
    return value


def right_sample(status):
    actual = (status.get("actual") or {}).get("right") or {}
    joints = actual.get("joint") or []
    link = actual.get("link6") or []
    command = ((status.get("controller") or {}).get("right") or {}).get("commanded_joint") or []
    return joints, link, command


def main():
    port = 60063
    log = sorted(Path(ROOT / "output").glob("vr_record_*.log"))[-1]
    log_from = log.stat().st_size
    stop = threading.Event()
    source = ReachSource()
    outcome = {}

    def forward():
        outcome["input"] = run_source(source, port=port, stop=stop, logger=lambda *a, **k: None)

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    samples = []
    failure = None
    try:
        deadline = time.monotonic() + 60
        while True:
            status = checked(port, "status")
            if status.get("input_connected") and status.get("device_connected") is True:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("mock input did not connect")
            time.sleep(0.2)
        if status.get("phase") == "paused":
            checked(port, "resume")
        # A previous check's source disconnecting changes the input identity;
        # the runner can pause on that fault counter after the first resume.
        for _ in range(10):
            status = checked(port, "status")
            if status.get("phase") == "running":
                break
            checked(port, "resume")
            time.sleep(0.4)
        else:
            raise RuntimeError("session did not stay running: %s %s"
                               % (status.get("phase"), status.get("reason")))
        origin = None
        best_y = None
        end = time.monotonic() + 11
        returned = False
        while time.monotonic() < end:
            status = checked(port, "status")
            joints, link, command = right_sample(status)
            samples.append({
                "t": round(time.monotonic(), 3),
                "phase": status.get("phase"),
                "reason": status.get("reason"),
                "joint": joints,
                "link": link,
                "command": command,
                "ik": ((status.get("controller") or {}).get("right") or {}).get("ik_status"),
            })
            if status.get("reason") == "arm_pose_invalid" or status.get("phase") == "error":
                failure = f"phase {status.get('phase')} reason {status.get('reason')}"
                break
            numbers = [float(v) for v in list(joints) + list(command)]
            if any(not math.isfinite(v) or abs(v) > math.pi + 0.05 for v in numbers):
                failure = f"right arm joint left one turn: {joints} cmd {command}"
                break
            if len(link) >= 3 and origin is None and status.get("phase") == "running":
                origin = list(link)
                best_y = link[1]
            if origin is not None and len(link) >= 3:
                best_y = max(best_y, link[1])
                if link[1] < origin[1] - 0.20:
                    failure = f"right wrist moved backward: {origin} -> {link}"
                    break
                if returned and link[1] < best_y - 0.15:
                    failure = f"right wrist fell back after the left arm returned: {best_y} -> {link[1]}"
                    break
            if not returned and time.monotonic() > end - 3.5:
                checked(port, "return_home_left", timeout=20)
                returned = True
            time.sleep(0.4)
        tail = log.read_text(errors="ignore")[log_from:]
        if "Invalid PhysX transform" in tail:
            failure = failure or "Invalid PhysX transform while the right arm was moving"
        if failure is None:
            if origin is None or best_y is None or best_y < origin[1] + 0.08:
                failure = f"right wrist did not reach forward: origin {origin} best_y {best_y}"
        if failure is None and not returned:
            failure = "left-arm return was not sent"
    finally:
        stop.set()
        thread.join(timeout=5)
    report = {
        "passed": failure is None,
        "failure": failure,
        "samples": len(samples),
        "log": str(log),
        "last": samples[-3:],
    }
    out = Path("/tmp/check_right_arm.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: report[k] for k in ("passed", "failure", "samples")}, ensure_ascii=False))
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
