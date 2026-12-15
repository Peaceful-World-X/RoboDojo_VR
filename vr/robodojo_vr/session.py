"""Pure episode state and freshness rules, without Isaac imports."""

import time
import uuid

# A busy scene can deliver tracking a few hundred milliseconds late. Dropping the
# episode at 200ms made the headset look disconnected and forced a new grip.
STALE_NS = 800_000_000
# A long physics step makes the headset look disconnected. Pausing for that
# must not open the jaws; reset() is what drops a held car.
STALL_REASONS = frozenset({
    "input_stale_or_invalid",
    "input_connection_changed",
    "input_connection_or_tracking_changed",
    "device_disconnected",
    "controller_tracking_invalid",
    "device_identity_changed",
})


def pause_keeps_grasp(reason):
    return reason in STALL_REASONS


def fresh(packet, now_ns=None):
    now_ns = time.monotonic_ns() if now_ns is None else now_ns
    if not packet or packet.get("connected") is not True or packet.get("stale") is not False:
        return False
    received = packet.get("received_monotonic_ns", 0)
    return (type(received) is int and 0 < received <= now_ns and now_ns - received <= STALE_NS
            and all(packet.get(side, {}).get("valid") is True for side in ("left", "right")))


def identity(packet):
    return tuple(packet.get(key) for key in ("stream_id", "device_id", "connection_generation"))


class Session:
    def __init__(self):
        self.new_episode()

    def new_episode(self):
        self.previous_episode_id = getattr(self, "episode_id", None)
        self.episode_id = str(uuid.uuid4())
        self.phase = "paused"
        self.reason = "operator_resume_required"
        self.input_identity = None
        self.resume_cutoff_ns = 0
        self.official_success = None
        self.saved_total = getattr(self, "saved_total", 0)

    def resume(self, packet, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if self.phase != "paused":
            raise ValueError("Resume is only allowed for a paused episode")
        if not fresh(packet, now_ns) or packet.get("episode_id") != self.episode_id:
            raise ValueError("Fresh valid input for this episode is required")
        self.input_identity = identity(packet)
        self.resume_cutoff_ns = now_ns
        self.phase, self.reason = "running", "operator_resumed"

    def pause(self, reason):
        if self.phase == "running":
            self.phase, self.reason = "paused", reason

    def can_step(self, packet, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if self.phase != "running":
            return False
        if not fresh(packet, now_ns):
            self.pause("input_stale_or_invalid")
            return False
        if packet.get("episode_id") != self.episode_id or identity(packet) != self.input_identity:
            self.pause("input_connection_changed")
            return False
        return packet["received_monotonic_ns"] > self.resume_cutoff_ns

    def ended(self, success, reason):
        self.phase, self.reason = "ended", reason
        self.official_success = bool(success)

    def already_saved(self, episode_id):
        """A second save click still names the episode that was just committed."""
        previous = getattr(self, "previous_episode_id", None)
        return bool(previous) and episode_id == previous

    def saved(self, result):
        if result.get("saved") is not True:
            self.phase, self.reason = "save_failed", "retry_save_or_discard"
            return False
        self.phase, self.reason = "saved", "save_complete"
        self.saved_total += 1
        return True

    def discarded(self):
        self.phase, self.reason = "discarded", "operator_discarded"
