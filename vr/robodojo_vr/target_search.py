"""Nearby alternatives that retain inward or tangential motion at a boundary."""
import numpy as np
from .mapping import angle, limited_tcp, pose


def retreat_targets(target, actual):
    target, actual = pose(target), pose(actual)
    delta = target[:3]-actual[:3]
    axes = np.argsort(-np.abs(delta))
    dropped = []
    for axis in axes:
        candidate = target.copy()
        candidate[axis] = actual[axis]
        dropped.append(candidate)
    def fraction(value):
        return limited_tcp(target, actual, max(1e-12, np.linalg.norm(delta)*value),
                           max(1e-12, angle(target[3:],actual[3:])*value))[0]
    position_only = target.copy()
    position_only[3:] = actual[3:]
    return [(dropped[0], fraction(.5)), (dropped[1], dropped[2]), (position_only, fraction(.15))]


def target_error(value, requested):
    # Compare feasible alternatives without trading much position for rotation.
    return float(np.linalg.norm(value[:3]-requested[:3]) + .05*angle(value[3:],requested[3:]))
