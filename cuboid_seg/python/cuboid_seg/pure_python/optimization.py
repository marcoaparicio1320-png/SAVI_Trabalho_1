"""Re-fit one cuboid to the points assigned to it (9 degrees of freedom).

Parameters x (9 numbers)
------------------------
    x = [ t (3) | w (3) | u (3) ]

    t : centre
    w : rotation INCREMENT as a rotation vector, applied to the current rotation R0
            R(w) = R0 @ exp([w]_x)            (exp = Rodrigues' formula)
        so R is always a proper rotation (never an arbitrary 3x3 matrix), and the
        optimisation starts at w = 0, far from the singularities of any angle set.
    u : log of the half-extents above a minimum
            h = h_min + exp(u)                (h > h_min > 0 for any u)

Residuals (all divided by sigma, so they are in units of the noise)
-------------------------------------------------------------------
For each point on face (j, s), with local coordinates q = R^T (p - t) and the
two in-face axes a, b:

    plane    q_j - s h_j                         distance to the face's plane
    bounds   max(0, |q_a| - h_a),  max(0, |q_b| - h_b)
                                                 how far it lies beyond the face's edges
    normal   w_n * (R^T n)_a,  w_n * (R^T n)_b   the normal should be +-e_j, so its
                                                 in-face components should vanish

(the sum of the first three squared is exactly the finite-face distance d^2).

For each SIDE of the box with no observed face (e.g. the back of a box seen
from the front), "tightness" pulls the side to the extent of the points on the
perpendicular faces. Along axis l those points are ~uniform on [-h_l, h_l], so
their (100 - qt)% percentile sits at h_l (1 - 2 qt/100):

    tightness   w_t sqrt(n) * ( h_l (1 - 2 qt/100) - percentile_(100-qt)(+-q_l) )

Without it nothing would stop an unobserved side from drifting away.

For points of OTHER boxes near this one (boxes cannot interpenetrate), with sd
their signed distance to this box:

    interior   w_in * max(0, -sd - 2 sigma)

Point residuals go through a robust loss rho (soft-L1 by default) so that
mis-assigned points have bounded influence; the tightness terms stay quadratic.
scipy.optimize.least_squares (trust-region reflective) minimises the sum of squares.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .cuboid import FACE_AXES, FACE_SIGNS, Cuboid
from ..params import SegmentationParams


def _robust(r: np.ndarray, loss: str, c: float) -> np.ndarray:
    """Signed residual r' with r'^2 = c^2 rho((r/c)^2), so that least_squares
    minimises a robust loss for these residuals and a plain one for others.
        soft_l1: rho(z) = 2 (sqrt(1 + z) - 1)     huber: z if z <= 1 else 2 sqrt(z) - 1
        cauchy:  rho(z) = log(1 + z)              linear: rho(z) = z"""
    if loss == "linear":
        return r
    z = (r / c) ** 2
    if loss == "soft_l1":
        rho = 2.0 * (np.sqrt(1.0 + z) - 1.0)
    elif loss == "huber":
        rho = np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0)
    elif loss == "cauchy":
        rho = np.log1p(z)
    else:
        raise ValueError(f"unknown loss {loss!r}")
    return np.sign(r) * c * np.sqrt(rho)


def _even_subsample(n: int, m: int) -> np.ndarray:
    """m evenly spread indices out of n. Deterministic on purpose: the same
    points give the same fit, so the Lloyd iteration can settle."""
    return np.linspace(0, n - 1, m).round().astype(int)


def optimize_cuboid(
    cuboid: Cuboid,
    points: np.ndarray,
    faces: np.ndarray,
    *,
    sigma: float,
    spacing: float,
    normals: np.ndarray | None = None,
    other_points: np.ndarray | None = None,
    params: SegmentationParams | None = None,
) -> Cuboid:
    """Return a copy of `cuboid` fitted to `points` (each assigned to a face in `faces`).
    `other_points`: points of the other boxes (for the no-interpenetration term)."""
    p = params or SegmentationParams()
    n = len(points)
    if n < 10:
        return cuboid.copy()
    if n > p.max_points_opt:
        sel = _even_subsample(n, p.max_points_opt)
        points, faces = points[sel], faces[sel]
        normals = normals[sel] if normals is not None else None
        n = p.max_points_opt

    j = FACE_AXES[faces]
    s = FACE_SIGNS[faces]
    a = (j + 1) % 3
    b = (j + 2) % 3  # the two in-face axes of each point's face
    rows = np.arange(n)
    R0 = cuboid.rotation.copy()
    h_min = p.min_half_extent_spacings * spacing
    h0 = np.maximum(cuboid.half_extents, 1.05 * h_min)
    x0 = np.concatenate([cuboid.center, np.zeros(3), np.log(h0 - h_min)])

    # Tightness terms: one per (axis l, side) that has no observed face.
    qt = p.extent_percentile
    shrink = 1.0 - 2.0 * qt / 100.0
    w_t = p.tightness_weight * np.sqrt(n)
    side_counts = np.zeros((3, 2), int)
    np.add.at(side_counts, (j, (s < 0).astype(int)), 1)
    tight_terms = []  # (axis l, side sign, points on perpendicular faces)
    for l in range(3):
        across = j != l
        if across.sum() < 10:
            continue
        for k, sign in enumerate((+1, -1)):
            if side_counts[l, k] < 10:
                tight_terms.append((l, sign, across))

    # Points of other boxes that could end up inside this one (selected once).
    other = np.zeros((0, 3))
    if other_points is not None and len(other_points) and p.interior_weight > 0:
        near = np.all(
            np.abs(cuboid.to_local(other_points)) <= h0 + 0.25 * h0.max() + 3 * sigma,
            axis=1,
        )
        other = other_points[near]
        if len(other) > p.max_points_opt:
            other = other[_even_subsample(len(other), p.max_points_opt)]
    margin = 2.0 * sigma

    def unpack(x):
        return (
            x[:3],
            R0 @ Rotation.from_rotvec(x[3:6]).as_matrix(),
            h_min + np.exp(x[6:9]),
        )

    def residuals(x):
        t, R, h = unpack(x)
        Q = (points - t) @ R  # local coordinates
        parts = [
            (Q[rows, j] - s * h[j]) / sigma,  # plane
            np.maximum(0.0, np.abs(Q[rows, a]) - h[a]) / sigma,  # bounds
            np.maximum(0.0, np.abs(Q[rows, b]) - h[b]) / sigma,
        ]
        if normals is not None and p.normal_residual_weight > 0:
            nl = normals @ R  # normals in local coordinates
            parts += [
                p.normal_residual_weight * nl[rows, a],
                p.normal_residual_weight * nl[rows, b],
            ]
        res = [_robust(np.concatenate(parts), p.robust_loss, p.robust_scale)]

        if tight_terms:
            r_t = [
                h[l] * shrink - np.percentile(sign * Q[m, l], 100 - qt)
                for l, sign, m in tight_terms
            ]
            res.append(w_t * np.asarray(r_t) / sigma)

        if len(other):
            d = np.abs((other - t) @ R) - h
            sd = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
            r_in = p.interior_weight * np.maximum(0.0, -sd - margin) / sigma
            res.append(_robust(r_in, p.robust_loss, p.robust_scale))
        return np.concatenate(res)

    sol = least_squares(
        residuals,
        x0,
        method="trf",
        x_scale="jac",
        max_nfev=p.max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    t, R, h = unpack(sol.x)
    return Cuboid(t, R, h, label=cuboid.label, face_support=cuboid.face_support.copy())
