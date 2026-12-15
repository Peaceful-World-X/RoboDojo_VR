"""Select a nearby valid revolute-joint solution instead of the first seed."""
import numpy as np


def choose_solution(candidates, success, reference, limits, rest, posture_weight=.1, max_jump=None):
    candidates = np.asarray(candidates, dtype=float)
    success = np.asarray(success, dtype=bool).reshape(-1)
    reference, rest = np.asarray(reference, dtype=float), np.asarray(rest, dtype=float)
    if candidates.ndim != 2 or candidates.shape != (len(success), 6):
        raise ValueError("Unexpected X5 IK candidate shape")
    low, high = limits
    weights = np.array([1., 1., 1., .5, .5, .3])
    choices = []
    if max_jump is not None and (not np.isfinite(max_jump) or max_jump <= 0):
        raise ValueError("IK jump limit must be finite and positive")
    for raw, valid in zip(candidates, success):
        if not valid or not np.isfinite(raw).all():
            continue
        value = raw.copy()
        # Equivalent revolute angles must remain inside the actual USD limits.
        for j in range(6):
            k = np.round((reference[j]-value[j])/(2*np.pi))
            lower = np.ceil((low[j]-value[j]-1e-5)/(2*np.pi))
            upper = np.floor((high[j]-value[j]+1e-5)/(2*np.pi))
            if lower > upper:
                break
            value[j] += 2*np.pi*np.clip(k, lower, upper)
        else:
            if np.any(value < low-1e-5) or np.any(value > high+1e-5):
                continue
            if max_jump is not None and np.max(np.abs(value-reference)) > max_jump:
                continue
            cost = np.sum(weights*(value-reference)**2) + posture_weight*np.sum(weights*(value-rest)**2)
            choices.append((float(cost), value))
    return min(choices, key=lambda item:item[0])[1].copy() if choices else None
