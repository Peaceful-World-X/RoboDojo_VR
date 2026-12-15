"""Compose a link pose onto a live articulation root.

The laptop's bottom point is stored on a child link. Reading that link from
the USD default time keeps the spawn pose, so the point never enters the
rack and the 80-point check cannot pass. The root pose comes from PhysX.
"""

import numpy as np


def quat_to_mat(quaternion):
    w, x, y, z = [float(value) for value in quaternion]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def quat_mul(left, right):
    aw, ax, ay, az = [float(value) for value in left]
    bw, bx, by, bz = [float(value) for value in right]
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=float,
    )


def compose_pose(parent, child):
    """Apply a child pose that is expressed in the parent frame."""
    parent = np.asarray(parent, dtype=float).reshape(7)
    child = np.asarray(child, dtype=float).reshape(7)
    rotation = quat_to_mat(parent[3:])
    position = parent[:3] + rotation @ child[:3]
    quaternion = quat_mul(parent[3:], child[3:])
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 1e-9:
        raise ValueError("Invalid link orientation")
    quaternion = quaternion / norm
    return np.concatenate([position, quaternion])
