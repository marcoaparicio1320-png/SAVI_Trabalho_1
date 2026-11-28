"""Face and edge numbering, shared by both implementations (see cuboid.rs / pure_python/cuboid.py).

Faces are numbered f = 2*j + (0 if s = +1 else 1), i.e. +x, -x, +y, -y, +z, -z.
Corner k has local coordinates (sx hx, sy hy, sz hz) with sign bits (k & 1, k & 2, k & 4).
"""

import numpy as np

FACE_AXES = np.array([0, 0, 1, 1, 2, 2])  # axis j of each face
FACE_SIGNS = np.array([+1, -1, +1, -1, +1, -1])  # sign s of each face
FACE_NAMES = ["+x", "-x", "+y", "-y", "+z", "-z"]
N_FACES = 6

# The 12 edges as pairs of corner indices (corner order: see Cuboid.corners).
EDGES = np.array(
    [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],  # parallel to local x
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],  # parallel to local y
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],  # parallel to local z
    ]
)


def face_index(axis: int, sign: int) -> int:
    """Face number f of face (axis j, sign s)."""
    return 2 * int(axis) + (0 if sign > 0 else 1)
