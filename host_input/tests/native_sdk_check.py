"""Exercise the installed native SDK using explicitly synthetic gRPC feedback."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def wait(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("Native callback timed out")


def check(binary):
    process = subprocess.Popen([binary], stdout=subprocess.PIPE, text=True)
    original_directory = Path.cwd()
    initialized = False
    try:
        port_line = process.stdout.readline().strip()
        assert port_line.startswith("FIXTURE_PORT="), port_line
        port = int(port_line.split("=", 1)[1])
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            Path("PXREASetting.ini").write_text(f"[Client]\nconnectAddr=127.0.0.1\nconnectPort={port}\n")
            import xrobotoolkit_sdk as sdk
            from robodojo_vr_input.protocol import make_input
            sdk.init()
            initialized = True

            def send(event, payload=None):
                command = {"event": event}
                if payload is not None:
                    command["payload"] = payload
                assert sdk.device_control_json("fixture-not-hardware", json.dumps(command)) == 0

            send("connect")
            wait(lambda: sdk.get_controller_snapshot()["connected"])
            generation = sdk.get_controller_snapshot()["connection_generation"]
            hand = {"pose": "1,2,3,0,0,0,1", "trigger": 0.2, "grip": 0.95}
            payload = {"timeStampNs": "12345", "Controller": {"left": hand, "right": hand}}
            send("frame", payload)
            wait(lambda: sdk.get_controller_snapshot()["frame_sequence"] > 0)
            first = sdk.get_controller_snapshot()
            assert first["left"]["valid"] and first["left"]["tracking_valid"] is None
            assert 0 <= time.monotonic_ns() - first["received_monotonic_ns"] < 200_000_000
            time.sleep(0.23)
            repeated = sdk.get_controller_snapshot()
            assert repeated["frame_sequence"] == first["frame_sequence"]
            assert repeated["received_monotonic_ns"] == first["received_monotonic_ns"]
            assert make_input(repeated, "fixture", "fixture", "mock", time.monotonic_ns())["stale"]
            payload["Controller"]["left"] = {"pose": "1,2,3"}
            send("frame", payload)
            wait(lambda: sdk.get_controller_snapshot()["frame_sequence"] > first["frame_sequence"])
            malformed = sdk.get_controller_snapshot()
            assert not malformed["left"]["valid"] and not malformed["left"]["pose_valid"]
            assert malformed["right"]["valid"]
            payload["Controller"]["left"] = {**hand, "trackingValid": False}
            send("frame", payload)
            wait(lambda: sdk.get_controller_snapshot()["frame_sequence"] > malformed["frame_sequence"])
            lost = sdk.get_controller_snapshot()
            assert lost["left"]["pose_valid"] and not lost["left"]["valid"]
            assert lost["left"]["tracking_valid"] is False
            send("missing")
            wait(lambda: not sdk.get_controller_snapshot()["connected"])
            disconnected = sdk.get_controller_snapshot()
            assert disconnected["connection_generation"] > generation
            assert disconnected["received_monotonic_ns"] == 0
            assert not disconnected["left"]["valid"]
            send("connect")
            wait(lambda: sdk.get_controller_snapshot()["connected"])
            reconnected = sdk.get_controller_snapshot()
            assert reconnected["connection_generation"] > disconnected["connection_generation"]
            assert reconnected["received_monotonic_ns"] == 0
            assert not reconnected["right"]["valid"]
            sdk.close()
            initialized = False
        return {"native_callback_tests": "passed", "synthetic_fixture": True,
                "real_headset_verified": False, "robot_actions_executed": 0}
    finally:
        if initialized:
            sdk.close()
        os.chdir(original_directory)
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1])), flush=True)
