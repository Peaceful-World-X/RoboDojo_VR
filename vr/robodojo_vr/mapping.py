"""Clutch-relative TCP mapping; all poses are metres and wxyz."""

import math
import numpy as np


def pose(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite seven-dimensional pose")
    length = np.linalg.norm(result[3:])
    if not 0.5 <= length <= 1.5:
        raise ValueError("Invalid quaternion")
    result = result.copy()
    result[3:] /= length
    return result


def multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


def inverse(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate(q, vector):
    return multiply(multiply(q, [0, *vector]), inverse(q))[1:]


def angle(a, b):
    return 2 * math.acos(float(np.clip(abs(np.dot(a, b)), 0, 1)))


def quaternion_fraction(value, fraction):
    value = pose([0, 0, 0, *value])[3:]
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Rotation fraction must be in [0, 1]")
    if value[0] < 0:
        value = -value
    half_angle = math.acos(float(np.clip(value[0], 0, 1)))
    if half_angle < 1e-8:
        return np.array([1., 0, 0, 0])
    return np.r_[math.cos(fraction*half_angle), value[1:]*math.sin(fraction*half_angle)/math.sin(half_angle)]


def compose(a, b):
    a, b = pose(a), pose(b)
    return np.r_[a[:3] + rotate(a[3:], b[:3]), multiply(a[3:], b[3:])]


def invert_transform(value):
    value = pose(value)
    q = inverse(value[3:])
    return np.r_[rotate(q, -value[:3]), q]


def limited_tcp(target, previous, max_translation, max_rotation):
    """Advance toward the latest target without exceeding either pose step."""
    target, previous = pose(target), pose(previous)
    if not np.isfinite([max_translation, max_rotation]).all() or min(max_translation, max_rotation) <= 0:
        raise ValueError("TCP step limits must be finite and positive")
    delta = target[:3] - previous[:3]
    distance = float(np.linalg.norm(delta))
    rotation = angle(previous[3:], target[3:])
    result = target.copy()
    if distance > max_translation:
        result[:3] = previous[:3] + delta * (max_translation / distance)
    if rotation > max_rotation:
        a, b = previous[3:], target[3:]
        if np.dot(a, b) < 0:
            b = -b
        half_angle = rotation / 2
        fraction = max_rotation / rotation
        result[3:] = (np.sin((1 - fraction) * half_angle) * a + np.sin(fraction * half_angle) * b) / np.sin(half_angle)
    return pose(result), distance > max_translation or rotation > max_rotation


class ClutchMapping:
    def __init__(self, config):
        self.rotation = pose([0, 0, 0, *config["vr_to_env_quaternion_wxyz"]])[3:]
        self.offset = pose(config["link6_to_tcp"])
        self.scale = float(config["translation_scale"])
        if not 0 < self.scale <= 2:
            raise ValueError("translation_scale must be in (0, 2]")
        self.rotation_scale = float(config.get("rotation_scale", 1.0))
        if not 0 <= self.rotation_scale <= 1:
            raise ValueError("rotation_scale must be in [0, 1]")
        self.press = float(config["clutch_press"])
        self.release = float(config["clutch_release"])
        if not 0 <= self.release < self.press <= 1:
            raise ValueError("Invalid clutch hysteresis")
        self.reset()

    def reset(self):
        self.engaged = False
        self.armed = False
        self.hand_anchor = None
        self.tcp_anchor = None
        self.previous_hand_rotation = None
        self.orientation_target = None

    def to_env(self, value):
        value = pose(value)
        return np.r_[rotate(self.rotation, value[:3]),
                     multiply(multiply(self.rotation, value[3:]), inverse(self.rotation))]

    def rebase(self, hand, tcp):
        """Remove blocked displacement while retaining the held clutch."""
        if not self.engaged:
            raise ValueError("Cannot rebase a released clutch")
        self.hand_anchor = self.to_env(hand["pose"])
        self.tcp_anchor = pose(tcp)
        self.previous_hand_rotation = self.hand_anchor[3:].copy()
        self.orientation_target = self.tcp_anchor[3:].copy()

    def update(self, hand, actual_link6):
        if not hand.get("valid"):
            self.reset()
            return None, "invalid"
        value = self.to_env(hand["pose"])
        grip = hand["grip"]
        if grip <= self.release:
            self.armed = True
            self.engaged = False
            self.previous_hand_rotation = self.orientation_target = None
            return None, "released"
        if not self.engaged and grip >= self.press and self.armed:
            self.hand_anchor = value
            self.tcp_anchor = compose(actual_link6, self.offset)
            self.engaged = True
            self.previous_hand_rotation = value[3:].copy()
            self.orientation_target = self.tcp_anchor[3:].copy()
            return self.tcp_anchor.copy(), "anchored"
        if not self.engaged:
            return None, "release_required"
        # Integrate small angular increments. Scaling an absolute SO(3)
        # rotation would flip direction when the hand passes 180 degrees.
        delta_q = quaternion_fraction(multiply(value[3:], inverse(self.previous_hand_rotation)), self.rotation_scale)
        self.orientation_target = pose([0,0,0,*multiply(delta_q,self.orientation_target)])[3:]
        self.previous_hand_rotation = value[3:].copy()
        target = np.r_[self.tcp_anchor[:3] + self.scale * (value[:3] - self.hand_anchor[:3]),
                       self.orientation_target]
        return pose(target), "engaged"

    def link_target(self, tcp):
        return compose(tcp, invert_transform(self.offset))


def guarded_joints(solution, previous, limits, dt, config, solution_reference=None):
    solution = np.asarray(solution, dtype=float)
    previous = np.asarray(previous, dtype=float)
    low, high = limits
    if solution.shape != (6,) or not np.isfinite(solution).all():
        return previous.copy(), "nonfinite_ik"
    if np.any(solution < low - 1e-5) or np.any(solution > high + 1e-5):
        return previous.copy(), "joint_limit"
    reference = previous if solution_reference is None else np.asarray(solution_reference, dtype=float)
    if reference.shape != (6,) or not np.isfinite(reference).all():
        return previous.copy(), "nonfinite_ik"
    if np.max(np.abs(solution - reference)) > config["max_solution_jump_rad"]:
        return previous.copy(), "ik_branch_jump"
    tau = float(config.get("joint_filter_tau_s", 0.0))
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("Joint filter time constant must be finite and nonnegative")
    alpha = 1 - math.exp(-dt / tau) if tau > 0 else 1.0
    difference = alpha * (solution - previous)
    step = config["joint_speed_rad_s"] * dt
    largest = float(np.max(np.abs(difference)))
    if largest > step:
        # Scale the joint move together: clipping each component independently
        # changes the IK path and can move the TCP in an unintended direction.
        difference *= step / largest
    return np.clip(previous + difference, low, high), "ok"


# Joint 1 is the base yaw. ±π still aims the upper arm backward: on
# sort_nesting_dolls_by_size_random the left shoulder walked from -1.69
# to -3.10 rad while the hand target kept moving outward. Normal following
# on that session stayed inside ±2.17 rad.
SHOULDER_YAW_LIMIT_RAD = 2.2


def teleop_joint_limits(low, high):
    """Keep teleop inside one turn, and the base yaw in front of the operator.

    The robot file allows ±10 rad. A solution out there folds the arm behind
    the operator, and the next hold copies that wound angle. Clamping every
    joint to ±π still lets joint 1 point the arm backward, so that yaw stops
    earlier and the arm holds instead of completing the turn.
    """
    low = np.maximum(np.asarray(low, dtype=float), -np.pi)
    high = np.minimum(np.asarray(high, dtype=float), np.pi)
    if low.shape != (6,) or high.shape != (6,):
        raise ValueError("Teleop joint limits are for the six X5 arm joints")
    low = low.copy()
    high = high.copy()
    low[0] = max(float(low[0]), -SHOULDER_YAW_LIMIT_RAD)
    high[0] = min(float(high[0]), SHOULDER_YAW_LIMIT_RAD)
    if np.any(low >= high):
        raise ValueError("Teleop joint limits collapsed")
    return low, high


JOINT_LIMIT_MARGIN_RAD = 0.05


def usable_arm_joints(measured, limits):
    """Reject a blown solver reading instead of clamping it onto ±π.

    Clamping 494846 rad onto the travel limit is what folded the right arm
    behind the base. None means keep the last command that was inside range.
    A small overshoot (a few hundredths of a radian) is a normal solver and
    contact artifact; it is clipped to the limit rather than pausing the whole
    episode. Anything past the margin is still rejected.
    """
    value = np.asarray(measured, dtype=float).reshape(-1)
    low, high = (np.asarray(bound, dtype=float) for bound in limits)
    if value.shape != (6,) or not np.isfinite(value).all():
        return None
    if np.any(value < low - JOINT_LIMIT_MARGIN_RAD) or np.any(value > high + JOINT_LIMIT_MARGIN_RAD):
        return None
    return np.clip(value, low, high)


def approach_joints(current, goal, max_step, limits=None):
    """Move toward a joint goal without exceeding one speed-limited step."""
    current = np.asarray(current, dtype=float).reshape(-1)
    goal = np.asarray(goal, dtype=float).reshape(-1)
    if current.shape != goal.shape or current.size == 0:
        raise ValueError("Joint vectors must match")
    if not np.isfinite(current).all() or not np.isfinite(goal).all():
        raise ValueError("Nonfinite joint target")
    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("Joint step must be positive")
    delta = goal - current
    largest = float(np.max(np.abs(delta)))
    if largest > max_step:
        delta = delta * (max_step / largest)
    result = current + delta
    if limits is not None:
        low, high = limits
        result = np.clip(result, low, high)
    return result
