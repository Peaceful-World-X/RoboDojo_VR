"""v1 JSON Lines framing and the device-input contract (not robot commands)."""

import json
import math

VERSION = 1
MAX_LINE_BYTES = 65536
STALE_NS = 800_000_000


class ProtocolError(ValueError):
    pass


def _reject_constant(value):
    raise ProtocolError(f"Non-finite JSON number: {value}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolError("Non-finite JSON number")
    return result


def encode(message):
    if not isinstance(message, dict) or type(message.get("version")) is not int or message["version"] != VERSION:
        raise ProtocolError("Expected a v1 message object")
    try:
        data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError) as exc:
        raise ProtocolError(str(exc)) from exc
    if len(data) > MAX_LINE_BYTES:
        raise ProtocolError("Message exceeds 64 KiB")
    return data + b"\n"


class JsonLines:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        messages = []
        while b"\n" in self.buffer:
            index = self.buffer.index(10)
            if index > MAX_LINE_BYTES:
                raise ProtocolError("Message exceeds 64 KiB")
            line = bytes(self.buffer[:index])
            del self.buffer[: index + 1]
            try:
                message = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
            except (ValueError, UnicodeError) as exc:
                raise ProtocolError(f"Invalid JSON: {exc}") from exc
            if not isinstance(message, dict) or type(message.get("version")) is not int or message["version"] != VERSION:
                raise ProtocolError("Expected a v1 message object")
            if not isinstance(message.get("type"), str):
                raise ProtocolError("Message type is required")
            messages.append(message)
        if len(self.buffer) > MAX_LINE_BYTES:
            raise ProtocolError("Message exceeds 64 KiB")
        return messages


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def canonical_hand(raw):
    """Validate SDK xyzw input and return normalized wxyz; never invent tracking."""
    pose = raw.get("pose") if isinstance(raw, dict) else None
    pose_valid = isinstance(pose, (list, tuple)) and len(pose) == 7 and all(_number(v) for v in pose)
    if pose_valid:
        norm = math.hypot(*pose[3:])
        pose_valid = 0.5 <= norm <= 1.5
    tracking = raw.get("tracking_valid") if isinstance(raw, dict) else None
    if tracking is not None and type(tracking) is not bool:
        tracking = None
        pose_valid = False
    canonical = None
    if pose_valid:
        canonical = [*pose[:3], pose[6] / norm, pose[3] / norm, pose[4] / norm, pose[5] / norm]
    trigger = raw.get("trigger", 0.0) if isinstance(raw, dict) else 0.0
    grip = raw.get("grip", 0.0) if isinstance(raw, dict) else 0.0
    axis = raw.get("axis", [0.0, 0.0]) if isinstance(raw, dict) else [0.0, 0.0]
    controls_valid = all(_number(v) and 0 <= v <= 1 for v in (trigger, grip))
    controls_valid &= isinstance(axis, (list, tuple)) and len(axis) == 2 and all(_number(v) and -1 <= v <= 1 for v in axis)
    buttons = {key: raw.get(key, False) if isinstance(raw, dict) else False for key in ("menu", "axis_click", "primary", "secondary")}
    controls_valid &= all(type(v) is bool for v in buttons.values())
    sdk_valid = isinstance(raw, dict) and raw.get("valid") is True
    return {
        "pose": canonical,
        "pose_valid": bool(pose_valid),
        "tracking_valid": tracking,
        "valid": bool(pose_valid and controls_valid and sdk_valid and tracking is not False),
        "trigger": trigger if _number(trigger) and 0 <= trigger <= 1 else 0.0,
        "grip": grip if _number(grip) and 0 <= grip <= 1 else 0.0,
        "axis": list(axis) if controls_valid else [0.0, 0.0],
        "buttons": {key: value if type(value) is bool else False for key, value in buttons.items()},
    }


def frame_age_ns(snapshot, now_ns):
    received = snapshot.get("received_monotonic_ns", 0)
    if type(received) is not int or received <= 0 or received > now_ns:
        return None
    return now_ns - received


def make_input(snapshot, stream_id, episode_id, source, now_ns):
    age = frame_age_ns(snapshot, now_ns)
    packet = {
        "version": VERSION, "type": "input", "stream_id": stream_id,
        "episode_id": episode_id, "source": source,
        "device_id": snapshot.get("device_id", ""),
        "connection_generation": snapshot.get("connection_generation", 0),
        "sequence": snapshot.get("frame_sequence", 0),
        "source_time_ns": snapshot.get("timestamp_ns", 0),
        "received_monotonic_ns": snapshot.get("received_monotonic_ns", 0),
        "sent_monotonic_ns": now_ns,
        "connected": snapshot.get("connected") is True,
        "stale": age is None or age > STALE_NS,
        "left": canonical_hand(snapshot.get("left", {})),
        "right": canonical_hand(snapshot.get("right", {})),
    }
    return packet


def validate_input(packet, episode_id, now_ns):
    if packet.get("version") != VERSION or packet.get("type") != "input":
        raise ProtocolError("Expected v1 input")
    for key in ("stream_id", "episode_id", "device_id"):
        if not isinstance(packet.get(key), str) or not packet[key]:
            raise ProtocolError(f"Missing {key}")
    if packet["episode_id"] != episode_id:
        raise ProtocolError("Old episode")
    if packet.get("source") not in ("real", "mock"):
        raise ProtocolError("Unknown source")
    for key in ("connection_generation", "sequence", "source_time_ns", "received_monotonic_ns", "sent_monotonic_ns"):
        if type(packet.get(key)) is not int or packet[key] < 0:
            raise ProtocolError(f"Invalid {key}")
    if packet.get("connected") is not True or packet.get("stale") is not False:
        raise ProtocolError("Disconnected or stale input")
    age = frame_age_ns(packet, now_ns)
    if age is None or age > STALE_NS:
        raise ProtocolError("Stale SDK frame")
    for side in ("left", "right"):
        hand = packet.get(side)
        if not isinstance(hand, dict):
            raise ProtocolError(f"Missing {side} hand")
        if type(hand.get("valid")) is not bool or type(hand.get("pose_valid")) is not bool:
            raise ProtocolError("Invalid validity flags")
        tracking = hand.get("tracking_valid")
        if tracking is not None and type(tracking) is not bool:
            raise ProtocolError("Invalid tracking state")
        pose = hand.get("pose")
        if hand["pose_valid"]:
            if not isinstance(pose, list) or len(pose) != 7 or not all(_number(v) for v in pose):
                raise ProtocolError("Invalid pose")
            if abs(math.hypot(*pose[3:]) - 1) > 1e-5:
                raise ProtocolError("Quaternion must be normalized")
        elif pose is not None:
            raise ProtocolError("Invalid pose must be null")
        if hand["valid"] and (not hand["pose_valid"] or tracking is False):
            raise ProtocolError("Inconsistent validity")
        if not all(_number(hand.get(k)) and 0 <= hand[k] <= 1 for k in ("trigger", "grip")):
            raise ProtocolError("Invalid analog input")
        axis = hand.get("axis")
        if not isinstance(axis, list) or len(axis) != 2 or not all(_number(v) and -1 <= v <= 1 for v in axis):
            raise ProtocolError("Invalid joystick")
        buttons = hand.get("buttons")
        if not isinstance(buttons, dict) or any(type(buttons.get(k)) is not bool for k in ("menu", "axis_click", "primary", "secondary")):
            raise ProtocolError("Invalid buttons")
    return packet
