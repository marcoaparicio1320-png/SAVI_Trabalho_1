"""Assign every point to a (cuboid, face) pair, or to 'outlier'.

Cost of explaining point p_i (normal n_i) by face f of cuboid k:

    E_ikf = d^2(p_i, face f) / sigma^2  +  lambda_n (1 - |n_i . n_f|)

    d^2   : squared distance to the FINITE face (Cuboid.face_sq_distances)
    n_f   : the face's outward normal; the absolute value makes the term
            independent of the (arbitrary) sign of the PCA normal n_i.

Each point takes the cheapest (k, f). If even that costs more than the outlier
cost c_out = outlier_sigmas^2, the point is an outlier and pays c_out. The
objective of a set of K boxes is therefore a truncated (robust) sum plus a
model-complexity penalty beta per box:

    J = sum_i min(min_{k,f} E_ikf, c_out) + beta K
"""

from __future__ import annotations

import numpy as np

from ..results import Assignment
from .cuboid import N_FACES, Cuboid


def face_costs(
    cuboid: Cuboid, points, normals, sigma: float, normal_weight: float
) -> np.ndarray:
    """(N,6) cost E of every point for every face of one cuboid (see module docstring)."""
    E = cuboid.face_sq_distances(points) / sigma**2
    if normals is not None and normal_weight > 0:
        E = E + normal_weight * (1.0 - np.abs(normals @ cuboid.face_normals().T))
    return E


def point_costs(
    cuboid: Cuboid, points, normals, sigma, normal_weight, outlier_cost
) -> np.ndarray:
    """(N,) cost of each point if this cuboid were the only box: min over its
    faces, truncated at the outlier cost."""
    return np.minimum(
        face_costs(cuboid, points, normals, sigma, normal_weight).min(1), outlier_cost
    )


def assign_points(
    points,
    cuboids,
    normals=None,
    *,
    sigma: float,
    normal_weight: float = 4.0,
    outlier_cost: float = 12.25,
    min_face_points: int = 10,
) -> Assignment:
    """Cheapest (cuboid, face) of every point, or outlier. Also stores on each
    cuboid how many points support each face (faces with fewer than
    `min_face_points` count as unobserved: 0)."""
    N, K = len(points), len(cuboids)
    if K == 0:
        return Assignment(
            -np.ones(N, int),
            -np.ones(N, int),
            np.full(N, outlier_cost),
            np.zeros((0, N_FACES), int),
        )
    # (N, K*6): column k*6 + f is the cost of face f of cuboid k.
    E = np.stack(
        [face_costs(c, points, normals, sigma, normal_weight) for c in cuboids], axis=1
    ).reshape(N, K * N_FACES)
    best = np.argmin(E, axis=1)
    cost = E[np.arange(N), best]
    labels, faces = best // N_FACES, best % N_FACES
    out = cost > outlier_cost
    labels[out] = -1
    faces[out] = -1
    cost[out] = outlier_cost

    support = np.zeros((K, N_FACES), int)
    np.add.at(support, (labels[~out], faces[~out]), 1)
    for k, c in enumerate(cuboids):
        c.face_support = np.where(support[k] >= min_face_points, support[k], 0)
    return Assignment(labels, faces, cost, support)


def objective(assignment: Assignment, n_boxes: int, penalty_per_box: float) -> float:
    """J = truncated assignment cost + beta * number of boxes."""
    return float(assignment.costs.sum() + penalty_per_box * n_boxes)
