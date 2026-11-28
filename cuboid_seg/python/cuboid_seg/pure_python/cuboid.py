"""The Cuboid class and the distance from points to its six FINITE faces.

Conventions (used everywhere in the package)
--------------------------------------------
A cuboid is (t, R, h):

    t : (3,)   centre, in world coordinates
    R : (3, 3) proper rotation (R^T R = I, det R = +1). Its COLUMNS are the
               box's local x, y, z axes written in world coordinates.
    h : (3,)   half side lengths along the local axes, h > 0

World <-> local coordinates:

    q = R^T (p - t)        (row-vector form used in the code: Q = (P - t) @ R)
    p = R q + t            (row-vector form:                  P = Q @ R.T + t)

Faces are numbered f = 2*j + (0 if s = +1 else 1), i.e. +x, -x, +y, -y, +z, -z.
Face (j, s) is the rectangle  { q : q_j = s h_j,  |q_l| <= h_l for l != j }
and its outward normal in world coordinates is  s * R[:, j].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from ..constants import EDGES as _EDGES
from ..constants import FACE_AXES, FACE_NAMES, FACE_SIGNS, N_FACES  # noqa: F401


def face_index(axis: int, sign: int) -> int:
    """Face number f of face (axis j, sign s)."""
    if axis not in (0, 1, 2) or sign not in (+1, -1):
        raise ValueError(f"invalid face (axis={axis}, sign={sign})")
    return 2 * axis + (0 if sign > 0 else 1)


def is_rotation(R: np.ndarray, atol: float = 1e-8) -> bool:
    R = np.asarray(R, dtype=float)
    return (
        R.shape == (3, 3)
        and np.allclose(R.T @ R, np.eye(3), atol=atol)
        and abs(np.linalg.det(R) - 1.0) < atol
    )


def project_to_rotation(M: np.ndarray) -> np.ndarray:
    """Closest proper rotation to M in the Frobenius norm (orthogonal Procrustes):
    with M = U S V^T,  R = U diag(1, 1, det(U V^T)) V^T."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=float))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


@dataclass
class Cuboid:
    center: np.ndarray  # t, (3,)
    rotation: np.ndarray  # R, (3, 3), columns = local axes in world coordinates
    half_extents: np.ndarray  # h, (3,), > 0
    label: int | None = None  # index of the box in a segmentation result
    # Number of points observed on each face (set by the assignment; 0 = not observed).
    face_support: np.ndarray = field(
        default_factory=lambda: np.zeros(N_FACES, dtype=int)
    )

    MIN_HALF_EXTENT = 1e-9

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=float).reshape(3)
        self.half_extents = np.asarray(self.half_extents, dtype=float).reshape(3)
        R = np.asarray(self.rotation, dtype=float).reshape(3, 3)
        if not is_rotation(R, atol=1e-6):
            raise ValueError(
                "rotation is not a proper rotation matrix "
                f"(|R^T R - I| = {np.abs(R.T @ R - np.eye(3)).max():.2e}, det = {np.linalg.det(R):.4f}). "
                "Use project_to_rotation() explicitly if you want to repair it."
            )
        self.rotation = project_to_rotation(R)  # remove tiny numerical drift
        if np.any(self.half_extents <= self.MIN_HALF_EXTENT):
            raise ValueError(f"half_extents must be > 0, got {self.half_extents}")
        self.face_support = np.asarray(self.face_support, dtype=int).reshape(N_FACES)

    @classmethod
    def from_rotvec(cls, center, rotvec, half_extents, **kw) -> "Cuboid":
        """Build from a rotation vector (axis * angle, radians)."""
        return cls(center, Rotation.from_rotvec(rotvec).as_matrix(), half_extents, **kw)

    def copy(self) -> "Cuboid":
        return Cuboid(
            self.center.copy(),
            self.rotation.copy(),
            self.half_extents.copy(),
            self.label,
            self.face_support.copy(),
        )

    # ------------------------------------------------------------------ basic properties
    @property
    def dimensions(self) -> np.ndarray:
        """Full side lengths 2h."""
        return 2.0 * self.half_extents

    @property
    def rotvec(self) -> np.ndarray:
        return Rotation.from_matrix(self.rotation).as_rotvec()

    def volume(self) -> float:
        return float(np.prod(self.dimensions))

    def face_areas(self) -> np.ndarray:
        """Area of each face, (6,). Face (j, s) spans the two other axes."""
        d = self.dimensions
        return np.array([d[1] * d[2], d[0] * d[2], d[0] * d[1]])[FACE_AXES]

    # ------------------------------------------------------------------ transforms
    def to_local(self, points: np.ndarray) -> np.ndarray:
        """World (N,3) -> local (N,3):  Q = (P - t) @ R."""
        return (
            np.atleast_2d(np.asarray(points, dtype=float)) - self.center
        ) @ self.rotation

    def to_world(self, local_points: np.ndarray) -> np.ndarray:
        """Local (N,3) -> world (N,3):  P = Q @ R^T + t."""
        return (
            np.atleast_2d(np.asarray(local_points, dtype=float)) @ self.rotation.T
            + self.center
        )

    # ------------------------------------------------------------------ geometry
    def corners(self) -> np.ndarray:
        """8 corners in world coordinates, (8,3). Corner k has local coordinates
        (sx hx, sy hy, sz hz), with sign bits (k & 1, k & 2, k & 4): 0 = '-', 1 = '+'."""
        k = np.arange(8)
        signs = np.stack([(k >> 0) & 1, (k >> 1) & 1, (k >> 2) & 1], axis=1) * 2 - 1
        return self.to_world(signs * self.half_extents)

    def edges(self) -> np.ndarray:
        """12 edges as pairs of corner indices, (12,2)."""
        return _EDGES.copy()

    def face_normals(self) -> np.ndarray:
        """Outward face normals in world coordinates, (6,3):  n_f = s R[:, j]."""
        return FACE_SIGNS[:, None] * self.rotation.T[FACE_AXES]

    def face_centers(self) -> np.ndarray:
        """Face centres in world coordinates, (6,3)."""
        local = np.zeros((N_FACES, 3))
        local[np.arange(N_FACES), FACE_AXES] = FACE_SIGNS * self.half_extents[FACE_AXES]
        return self.to_world(local)

    # ------------------------------------------------------------------ distances
    def face_sq_distances(self, points: np.ndarray) -> np.ndarray:
        """Squared distance from world points (N,3) to each of the 6 FINITE faces, (N,6).

        In local coordinates the closest point of face (j, s) is found by fixing
        q_j = s h_j and clamping the two other coordinates into [-h_l, h_l]
        (the two in-face directions are independent). Hence, exactly:

            d^2 = (q_j - s h_j)^2  +  sum_{l != j} max(0, |q_l| - h_l)^2

        The first term is the distance to the supporting plane; the second one
        is how far the point lies beyond the rectangle's edges (0 if within).
        Columns are in face order +x, -x, +y, -y, +z, -z.
        """
        Q = self.to_local(points)
        h = self.half_extents
        excess_sq = np.maximum(0.0, np.abs(Q) - h) ** 2  # (N,3), shared by all faces
        plane_off = (
            Q[:, FACE_AXES] - FACE_SIGNS * h[FACE_AXES]
        )  # (N,6) offset from each plane
        in_face_excess = (
            excess_sq.sum(1, keepdims=True) - excess_sq[:, FACE_AXES]
        )  # sum over l != j
        return plane_off**2 + in_face_excess

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to the SOLID box (negative inside), (N,):
        with d = |q| - h:   sd = ||max(d, 0)|| + min(max_l d_l, 0).
        Note |sd| = sqrt(min_f d_f^2) for points on either side of the surface."""
        d = np.abs(self.to_local(points)) - self.half_extents
        return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(
            d.max(axis=1), 0.0
        )

    def __repr__(self) -> str:
        fmt = dict(precision=3, suppress_small=True)
        return (
            f"Cuboid(label={self.label}, center={np.array2string(self.center, **fmt)}, "
            f"dims={np.array2string(self.dimensions, **fmt)}, "
            f"rotvec={np.array2string(self.rotvec, **fmt)})"
        )
