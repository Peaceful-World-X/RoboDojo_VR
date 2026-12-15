"""Explicit synthetic SDK-style input and operator commands for isolated tests."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "host_input")]
from robodojo_vr.operator import command
from robodojo_vr_input.sources import MockSource
from robodojo_vr_input.bridge import run_source


class GentleSource(MockSource):
    def __init__(self):
        super().__init__()
        self.release_until = float("inf")
        self.connected = True
        self.frozen = None
        self.generation = 1
        self.motion = True
    def snapshot(self):
        if self.frozen is not None:
            return copy.deepcopy(self.frozen)
        result = super().snapshot()
        result["connected"] = self.connected
        result["connection_generation"] = self.generation
        elapsed = (result["received_monotonic_ns"] - self.started_ns) / 1e9
        for side in ("left", "right"):
            result[side]["grip"] = 0 if time.monotonic() < self.release_until else 1
            result[side]["trigger"] = .05
            result[side]["pose"][1] = 1.0 + (.005 * math.sin(elapsed) if self.motion else 0)
            result[side]["pose"][2] = 0
        return result
    def reanchor(self):
        self.release_until = time.monotonic() + .4


def checked(port, name, **kwargs):
    value = command("127.0.0.1", port, name, **kwargs)
    if not value.get("ok"):
        raise RuntimeError(f"{name}: {value}")
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=60063)
    p.add_argument("--duration", type=float, default=10)
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    stop = threading.Event()
    source = GentleSource()
    events = []
    outcome = {}
    def log(event, **values):
        if event != "input_status":
            events.append({"event": event, **values})
    def forward():
        outcome["input"] = run_source(source, port=args.port, stop=stop, logger=log)
    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    report = {"source": "mock", "real_headset_verified": False}
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                status = checked(args.port, "status")
                if status["input_connected"]:
                    source.reanchor()
                    status = checked(args.port, "resume")
                    break
            except (OSError, RuntimeError):
                if time.monotonic() > deadline:
                    raise
            time.sleep(.2)
        report["initial_resume"] = status
        time.sleep(args.duration)
        if not args.profile_only:
            source.frozen = source.snapshot()
            # The session pauses after STALE_NS (800 ms), not 200 ms.
            time.sleep(.9)
            paused = checked(args.port, "status")
            if paused["phase"] != "paused":
                raise AssertionError("Stale input did not pause")
            time.sleep(.5)
            stationary = checked(args.port, "status")
            if stationary["frames"] != paused["frames"] or stationary["actual"] != paused["actual"]:
                raise AssertionError("Physics/recording advanced during stale pause")
            report["stale_pause"] = {"frames": stationary["frames"], "physics_and_recording_frozen": True}
            source.frozen = None
            source.generation += 1
            time.sleep(.3)
            if checked(args.port, "status")["phase"] != "paused":
                raise AssertionError("Connection recovery resumed automatically")
            source.reanchor()
            checked(args.port, "resume")
            time.sleep(2)
        report["before_save"] = checked(args.port, "status")
        if args.profile_only and report["before_save"]["phase"] != "running":
            raise AssertionError("Continuous profile was interrupted: " + report["before_save"]["reason"])
        report["save"] = checked(args.port, "save", timeout=300)
        if not report["save"].get("saved"):
            raise AssertionError("Save was not confirmed")
        after_save = checked(args.port, "status")
        time.sleep(.3)
        if checked(args.port, "status")["frames"] != after_save["frames"]:
            raise AssertionError("Saved episode kept recording")
        if not args.profile_only:
            old = report["before_save"]["episode_id"]
            reset = checked(args.port, "reset", timeout=120)
            if reset["episode_id"] == old:
                raise AssertionError("Reset did not change episode")
            time.sleep(.4)
            source.reanchor()
            checked(args.port, "resume")
            time.sleep(1)
            report["discard"] = checked(args.port, "discard")
            if checked(args.port, "status")["saved_total"] != 1:
                raise AssertionError("Discard incorrectly incremented save count")
        report["quit"] = checked(args.port, "quit")
        report["passed"] = True
    finally:
        stop.set()
        thread.join(timeout=5)
        report.update(outcome)
        report["events"] = events
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("events", "before_save")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
