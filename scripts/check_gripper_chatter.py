"""Live check that a closing gripper does not shake on a block.

Moves the right hand onto the nearest rigid block, closes the gripper, and
fails if the two jaws swap sides or spring more than 8 mm apart.
"""
import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input")]
from robodojo_vr.operator import command
from robodojo_vr.mapping import compose, pose
from robodojo_vr_input.bridge import run_source
from robodojo_vr_input.sources import MockSource

SCALE = 0.7
CFG = json.loads((ROOT / "config/vr.json").read_text())
TCP_OFFSET = CFG["link6_to_tcp"]


def checked(port, name, timeout=40):
    value = command("127.0.0.1", port, name, timeout=timeout)
    if not value.get("ok"):
        raise RuntimeError(f"{name}: {value}")
    return value


def tcp_from_link(link):
    # Same link6_to_tcp transform the controller uses; the config is the
    # single source of truth (0.129 m is the pad centre, not the finger tip).
    return compose(pose(link), pose(TCP_OFFSET))[:3].tolist()


class GraspSource(MockSource):
    def __init__(self):
        super().__init__()
        self.connected = True
        self.generation = 1
        self.engage_at = time.monotonic() + 0.5
        self.travel = [0.0, 0.0, 0.0]  # vr xyz added after engage
        self.trigger = 0.05

    def snapshot(self):
        result = super().snapshot()
        result["connected"] = True
        result["connection_generation"] = self.generation
        closed = time.monotonic() >= self.engage_at
        for side in ("left", "right"):
            result[side]["grip"] = 1.0 if closed else 0.0
            result[side]["trigger"] = 0.05
            result[side]["pose"][1] = 1.0
            result[side]["pose"][2] = 0.0
        result["right"]["pose"][0] = 0.2 + self.travel[0]
        result["right"]["pose"][1] = 1.0 + self.travel[1]
        result["right"]["pose"][2] = self.travel[2]
        result["right"]["trigger"] = self.trigger
        return result


def env_to_vr(delta):
    # Inverse of +90 deg about X, then undo translation_scale.
    return [delta[0] / SCALE, delta[2] / SCALE, -delta[1] / SCALE]


def main():
    port = 60063
    log = sorted((ROOT / "output").glob("vr_record_*.log"))[-1]
    log_from = log.stat().st_size
    stop = threading.Event()
    source = GraspSource()
    outcome = {}

    def forward():
        outcome["input"] = run_source(source, port=port, stop=stop, logger=lambda *a, **k: None)

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    failure = None
    samples = []
    try:
        deadline = time.monotonic() + 40
        while True:
            status = checked(port, "status")
            if status.get("device_connected") is True and status.get("input_connected"):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("mock input did not connect")
            time.sleep(0.2)
        if status.get("phase") == "paused":
            checked(port, "resume")
        # Keep the grip released while the runner settles the new input
        # identity. A blind timer missed this window when the runner paused,
        # leaving the clutch in release_required and the jaws open.
        source.engage_at = time.monotonic() + 3600
        # The previous check's mock source disconnecting changes the input
        # identity. The runner pauses on that fault counter, often after the
        # first resume, so wait until the session actually stays running.
        for _ in range(10):
            status = checked(port, "status")
            if status.get("phase") == "running":
                break
            checked(port, "resume")
            time.sleep(0.4)
        else:
            raise RuntimeError("session did not stay running: %s %s"
                               % (status.get("phase"), status.get("reason")))
        status = checked(port, "status")
        clutch = None
        for _ in range(25):
            status = checked(port, "status")
            clutch = ((status.get("controller") or {}).get("right") or {}).get("clutch")
            if clutch == "released":
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("clutch did not release: %s" % clutch)
        source.engage_at = time.monotonic()
        for _ in range(25):
            status = checked(port, "status")
            clutch = ((status.get("controller") or {}).get("right") or {}).get("clutch")
            if clutch == "engaged":
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("clutch did not engage: %s" % clutch)
        status = checked(port, "status")
        link = ((status.get("actual") or {}).get("right") or {}).get("link6")
        if not link or len(link) < 7:
            raise RuntimeError(f"no right wrist: {status.get('actual')}")
        origin = tcp_from_link(link)
        blocks = []
        for row in status.get("scene_poses") or []:
            if row.get("kind") != "Rigid":
                continue
            pos = row.get("pos") or []
            if len(pos) < 3:
                continue
            blocks.append((math.dist(origin, pos), row.get("name"), pos))
        if not blocks:
            raise RuntimeError("no rigid poses")
        blocks.sort()
        _dist, name, block = blocks[0]
        goal = [block[0], block[1], block[2] + 0.0175]
        print(f"block {name} at {block} grasp {['%.3f'%v for v in goal]} from tcp {['%.3f'%v for v in origin]}", flush=True)
        delta = [goal[i] - origin[i] for i in range(3)]
        vr = env_to_vr(delta)
        steps = 120  # 6 s, each input step well under the 0.25 m pose-jump limit
        for i in range(1, steps + 1):
            source.travel = [vr[k] * i / steps for k in range(3)]
            time.sleep(0.05)
        # Close the loop on the measured TCP. The open-loop travel can stop a
        # centimetre or two short after a contact or a reset.
        for _ in range(20):
            status = checked(port, "status")
            link = ((status.get("actual") or {}).get("right") or {}).get("link6")
            if not link or len(link) < 7:
                break
            tcp = tcp_from_link(link)
            error = [goal[i] - tcp[i] for i in range(3)]
            if max(abs(v) for v in error) < 0.004:
                break
            correction = env_to_vr(error)
            source.travel = [source.travel[i] + 0.7 * correction[i] for i in range(3)]
            time.sleep(0.25)
        source.trigger = 1.0
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            status = checked(port, "status")
            fingers = ((status.get("actual") or {}).get("right") or {}).get("fingers") or []
            link = ((status.get("actual") or {}).get("right") or {}).get("link6") or []
            trig = ((status.get("input") or {}).get("right") or {}).get("trigger")
            cmd = ((status.get("controller") or {}).get("right") or {}).get("commanded_grip")
            samples.append((fingers, link[:3] if link else [], trig, cmd, source.trigger))
            time.sleep(0.25)
        gaps = []
        flips = 0
        prev = None
        means = []
        print("close samples", samples, flush=True)
        for fingers, _link, _trig, _cmd, _src in samples:
            if len(fingers) < 2:
                continue
            gap = abs(fingers[0] - fingers[1])
            gaps.append(gap)
            means.append(0.5 * (fingers[0] + fingers[1]))
            sign = fingers[0] - fingers[1]
            if prev is not None and sign * prev < 0 and abs(sign) > 0.002:
                flips += 1
            prev = sign
        tail = log.read_text(errors="ignore")[log_from:]
        if "Invalid PhysX transform" in tail:
            failure = "Invalid PhysX transform during the grasp"
        elif not means or min(means) > 0.036:
            failure = f"gripper did not close; means {[round(v,4) for v in means[-4:]]}"
        elif min(means) < 0.004:
            failure = f"gripper closed in free space, missed the block; means {[round(v,4) for v in means[-4:]]}"
        elif gaps and max(gaps) > 0.008:
            failure = f"jaws sprang apart by {max(gaps):.4f} m"
        elif flips > 1:
            failure = f"jaws swapped {flips} times"
        print("means", [round(v, 4) for v in means], "gaps", [round(v, 4) for v in gaps], "flips", flips, flush=True)
    finally:
        stop.set()
        thread.join(timeout=5)
    report = {
        "passed": failure is None,
        "failure": failure,
        "samples": len(samples),
        "means": [round(v, 6) for v in means],
        "gaps": [round(v, 6) for v in gaps],
        "flips": flips,
        "object": name,
        "block": block,
        "goal": goal,
    }
    Path("/tmp/check_gripper_chatter.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("passed", "failure", "samples")}))
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
