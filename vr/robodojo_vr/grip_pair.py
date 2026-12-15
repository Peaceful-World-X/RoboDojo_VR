"""Keep both gripper jaws on one opening and holding after contact.

The official limiter steps the target about 9 mm into a block on every
physics step. Separation then throws that jaw back out, and the two jaws
swap which one is buried. Both jaws therefore share one target.

A close advances the target past the *leading* jaw, so the opening keeps
shrinking even when the other jaw is already on the object. Once a close
stops making progress the target stays a preload inside the contact. A
position target that sits exactly on the measured jaw produces no force,
which is why a grasped object could be lifted but not held tight.
"""

PHYSICS_DT_S = 0.004
CLOSE_STEP_M = 0.0015
OPEN_STEP_M = 0.004
# Distance the position target stays inside the contact once a close stalls.
# At the 2300 N/m jaw stiffness this is about 9 N per jaw, enough for the
# 0.5 kg mass cap without crushing a light object.
PRELOAD_M = 0.004
# A jaw cannot go past its own lower travel stop. Do not preload there.
CLOSE_FLOOR_M = 0.0005
STALL_PROGRESS_M = 0.0004
# Wider than this, one jaw has left the other. The gripper check uses the
# same 8 mm. A pliers handle is a 15 mm bar beside a 30 mm slot: the free jaw
# keeps diving into the slot while the other sits on the bar.
SPREAD_M = 0.008
EPS = 1e-5


def paired_grip_command(current, commanded, state):
    """Return shared jaw targets, per-jaw velocities, and the next state.

    `state` is the dict returned last step, or None. A close counts as stalled
    only after a previous close command failed to reduce the mean opening. The
    first close from a resting pose still moves.
    """
    current = [float(value) for value in current]
    commanded = [float(value) for value in commanded]
    if len(current) != len(commanded) or not current:
        raise ValueError("Gripper jaws and targets must match")
    if any(value != value for value in current + commanded):
        raise ValueError("Gripper command is not finite")
    state = state or {}
    previous_mean = state.get("mean")
    attempted = state.get("attempted")
    mean = sum(current) / len(current)
    goal = sum(commanded) / len(commanded)
    leading = min(current)
    lagging = max(current)
    gap = lagging - leading
    closing = goal < mean - EPS
    opening = goal > mean + EPS
    progress = None if previous_mean is None else previous_mean - mean
    tried_to_close = (
        attempted is not None and previous_mean is not None and attempted < previous_mean - EPS
    )
    stalled = tried_to_close and progress is not None and progress < STALL_PROGRESS_M
    previous_jaws = state.get("jaws")
    motion = None
    if previous_jaws is not None and len(previous_jaws) == len(current):
        motion = [current[index] - float(previous_jaws[index]) for index in range(len(current))]
    reseat = False
    if closing and gap > SPREAD_M and motion is not None:
        lead_index = min(range(len(current)), key=lambda index: current[index])
        lag_index = max(range(len(current)), key=lambda index: current[index])
        diving = motion[lead_index] < -STALL_PROGRESS_M
        lag_held = motion[lag_index] >= -STALL_PROGRESS_M
        # The jaw in the slot is still closing and the jaw on the handle is not.
        # A buried jaw with the other jaw still coming in is the opposite case
        # and must keep closing, or a block slips out.
        if diving and lag_held:
            reseat = True
        elif state.get("reseat") and lag_held:
            reseat = True

    if reseat and closing:
        # Bring the jaw in the slot back to the handle. The preload stays, so
        # the jaw on the bar still squeezes.
        target = lagging - PRELOAD_M
    elif stalled and closing:
        # Hold force against the object instead of freezing on its surface.
        target = leading - PRELOAD_M if leading > CLOSE_FLOOR_M else leading
    elif closing:
        # Command past the leading jaw: the blocked jaw is held by contact and
        # the free jaw keeps closing. Equalising to the mean leaves the opening
        # unchanged, which is what made a thin object impossible to grip.
        target = max(goal, leading - CLOSE_STEP_M)
    elif opening:
        target = min(goal, max(current) + OPEN_STEP_M)
    else:
        target = mean
    if target < 0.0:
        target = 0.0
    position = [target] * len(current)
    velocity = []
    for value in current:
        if stalled and closing and not reseat:
            # Position error supplies the squeeze; a velocity feed-forward
            # would walk the jaw into the object.
            speed = 0.0
        else:
            speed = (target - value) / PHYSICS_DT_S
            speed = max(-1.2, min(1.2, speed))
        velocity.append(speed)
    return position, velocity, {
        "mean": mean, "attempted": target, "gap": gap, "jaws": current, "reseat": reseat,
    }
