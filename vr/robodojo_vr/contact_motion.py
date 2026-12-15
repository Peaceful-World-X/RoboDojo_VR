"""Follow the pose physics actually returned, not the commanded pose.

Pressing a position target into a table used to keep integrating the target
past the surface. Nothing in the target then matched where the arm was, and
the next motion started from the wrong place. These helpers detect a contact
from the measured pose and apply the operator's motion on top of it.
"""

import numpy as np

from .mapping import inverse, multiply, pose

# A measured TCP that moved less than this since the previous tick is treated
# as held by contact, not as ordinary actuator lag.
STUCK_TRAVEL_M = 0.002


def sticking_direction(commanded, actual, previous=None, travelled=STUCK_TRAVEL_M):
    """Return the unit press direction when the arm is held, else None."""
    commanded = np.asarray(commanded, dtype=float).reshape(-1)
    actual = np.asarray(actual, dtype=float).reshape(-1)
    previous = None if previous is None else np.asarray(previous, dtype=float).reshape(-1)
    if commanded.size < 3 or actual.size < 3:
        raise ValueError("Poses must have a position")
    if previous is not None and previous.size >= 3:
        if float(np.linalg.norm(actual[:3] - previous[:3])) > travelled:
            return None
    delta = commanded[:3] - actual[:3]
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length) or length <= 1e-6:
        return None
    return delta / length


def slide_on_contact(desired, surface, normal):
    """Remove the component that presses into a surface.

    Returns the filtered pose and the signed distance into the surface.
    A positive value means the desired pose is behind the surface.
    """
    desired = pose(desired)
    surface = pose(surface)
    normal = np.asarray(normal, dtype=float).reshape(3)
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length <= 1e-9:
        raise ValueError("Surface normal must be nonzero")
    normal = normal / length
    into = float(np.dot(desired[:3] - surface[:3], normal))
    filtered = desired.copy()
    if into > 0.0:
        filtered[:3] = desired[:3] - into * normal
    return filtered, into


def follow_measured(measured, pressed, previous):
    """Apply the operator's incremental motion to the measured pose."""
    measured = pose(measured)
    pressed = pose(pressed)
    previous = pose(previous)
    result = measured.copy()
    result[:3] = measured[:3] + (pressed[:3] - previous[:3])
    delta = multiply(pressed[3:], inverse(previous[3:]))
    quaternion = multiply(delta, measured[3:])
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 1e-9:
        raise ValueError("Invalid measured orientation")
    result[3:] = quaternion / norm
    return result
