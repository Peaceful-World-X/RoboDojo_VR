"""Receive-frame button edges; held buttons never fire after reconnect/reset."""

from .session import identity


def untracked_hand(hand):
    """True for the headset's placeholder pose, which carries no buttons.

    A live controller is not bit-exact at the origin with an identity
    quaternion. That pose is what the stream sends for a controller it is
    not tracking, and the menu and face buttons in it stay false.
    """
    if not isinstance(hand, dict):
        return False
    pose = hand.get("pose")
    if not isinstance(pose, (list, tuple)) or len(pose) != 7:
        return False
    try:
        values = [float(item) for item in pose]
    except (TypeError, ValueError):
        return False
    return (all(abs(value) <= 1e-8 for value in values[:3])
            and abs(values[3] - 1.0) <= 1e-8
            and all(abs(value) <= 1e-8 for value in values[4:]))


class ButtonCommands:
    MAP = {("left", "menu"): ("toggle_pause", False),
           ("left", "primary"): ("next", True),
           ("left", "secondary"): ("reset", True),
           ("left", "axis_click"): ("return_home_left", False),
           ("right", "primary"): ("save", True),
           ("right", "secondary"): ("discard", True),
           ("right", "axis_click"): ("return_home_right", False)}
    STICKS = {("left", "axis_click"): "return_home_left",
              ("right", "axis_click"): "return_home_right"}

    def __init__(self):
        self.key = None
        self.down = {}
        self.presses = {}

    def update(self, packet):
        key = identity(packet) + (packet["episode_id"],)
        buttons = {(side, name): packet[side]["buttons"][name] for side, name in self.MAP}
        if key != self.key:
            self.key, self.down, self.presses = key, buttons, {}
            return []
        # A bad pose frame must not swallow a stick press. Other keys stay
        # quiet until the next valid frame so a glitch cannot save or switch.
        if not all(packet[side]["valid"] for side in ("left", "right")):
            result = []
            down = dict(self.down)
            for button, name in self.STICKS.items():
                pressed = buttons[button]
                if pressed and not self.down.get(button, False):
                    result.append(name)
                down[button] = pressed
            self.down = down
            return result
        result = []
        now = packet["received_monotonic_ns"]
        for button, (name, double) in self.MAP.items():
            if buttons[button] and not self.down.get(button, False):
                previous = self.presses.get(button)
                if not double or (previous is not None and 0 < now - previous <= 400_000_000):
                    result.append(name)
                    self.presses.pop(button, None)
                else:
                    self.presses[button] = now
        self.down = buttons
        return result
