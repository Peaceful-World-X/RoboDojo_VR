import copy
import importlib
import math
import time


class RealSource:
    name = "real"

    def __init__(self):
        self.sdk = importlib.import_module("xrobotoolkit_sdk")
        self.closed = False
        self.sdk.init()
        try:
            self.snapshot()
        except Exception:
            self.close()
            raise

    def snapshot(self):
        result = self.sdk.get_controller_snapshot()
        if "frame_sequence" not in result or "received_monotonic_ns" not in result:
            raise RuntimeError("SDK is outdated: install the phase-one SDK wheel with receive timestamps")
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            self.sdk.close()


class MockSource:
    """Explicit synthetic input, with SDK-like xyzw poses and frame timing."""
    name = "mock"

    def __init__(self, hz=90):
        self.period_ns = int(1e9 / hz)
        self.sequence = 0
        self.received_ns = 0
        self.started_ns = time.monotonic_ns()
        self.latest = None

    def snapshot(self):
        now = time.monotonic_ns()
        sequence = 1 + (now - self.started_ns) // self.period_ns
        if self.latest is None or sequence != self.sequence:
            self.sequence = sequence
            self.received_ns = self.started_ns + (sequence - 1) * self.period_ns
            phase = (self.received_ns - self.started_ns) / 1e9
            hands = {}
            for side, sign in (("left", -1), ("right", 1)):
                hands[side] = {
                    "valid": True, "pose_valid": True, "tracking_valid": None,
                    "pose": [sign * 0.2, 1.0, 0.05 * math.sin(phase), 0.0, 0.0, 0.0, 1.0],
                    "trigger": (math.sin(phase) + 1) / 2, "grip": 1.0,
                    "axis": [0.0, 0.0], "menu": False, "axis_click": False,
                    "primary": False, "secondary": False,
                }
            self.latest = {
                "connected": True, "connection_generation": 1, "device_id": "synthetic-controller",
                "frame_sequence": self.sequence, "received_monotonic_ns": self.received_ns,
                "timestamp_ns": self.received_ns, **hands,
            }
        return copy.deepcopy(self.latest)

    def close(self):
        pass
