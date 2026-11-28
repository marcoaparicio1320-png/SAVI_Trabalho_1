"""Synthetic test data: noisy surface points of (touching) boxes, as if scanned
from many viewpoints and with the floor already removed."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import Cuboid
from .constants import FACE_AXES, FACE_SIGNS, N_FACES


def sample_cuboid_surface(
    cuboid: Cuboid,
    n_points: int,
    rng: np.random.Generator,
    faces=None,
    noise_sigma: float = 0.0,
):
    """Points uniformly distributed (by area) on the chosen faces of a cuboid.

    faces       : face indices or a boolean mask (6,); None = all six faces
    noise_sigma : std of isotropic Gaussian noise added to the points
    Returns (points (N,3), face id of each point (N,))."""
    faces = np.arange(N_FACES) if faces is None else np.asarray(faces)
    if faces.dtype == bool:
        faces = np.flatnonzero(faces)
    areas = cuboid.face_areas()[faces]
    face_ids = rng.choice(faces, size=n_points, p=areas / areas.sum())
    h = cuboid.half_extents
    Q = rng.uniform(-1.0, 1.0, (n_points, 3)) * h
    j = FACE_AXES[face_ids]
    Q[np.arange(n_points), j] = (
        FACE_SIGNS[face_ids] * h[j]
    )  # put each point on its face
    P = cuboid.to_world(Q)
    if noise_sigma > 0:
        P = P + rng.normal(0.0, noise_sigma, P.shape)
    return P, face_ids


def place_on_face(
    base: Cuboid, face: int, half_extents, spin_deg=0.0, offset=(0.0, 0.0)
) -> Cuboid:
    """A new box resting flat on face `face` of `base` (touching it), turned by
    `spin_deg` about that face's normal and shifted by `offset` along the face."""
    j, s = FACE_AXES[face], FACE_SIGNS[face]
    a, b = [l for l in range(3) if l != j]
    h = np.asarray(half_extents, float)
    n = s * base.rotation[:, j]
    R = Rotation.from_rotvec(np.deg2rad(spin_deg) * n).as_matrix() @ base.rotation
    centre = (
        base.center
        + n * (base.half_extents[j] + h[j])
        + offset[0] * base.rotation[:, a]
        + offset[1] * base.rotation[:, b]
    )
    return Cuboid(centre, R, h)


def touching_boxes_cloud(
    cuboids,
    rng: np.random.Generator,
    density: float = 40000.0,
    noise_sigma: float = 0.002,
    outlier_fraction: float = 0.01,
    floor_z: float | None = 0.0,
):
    """Multi-view-like scan of several (possibly touching) boxes.

    Every face is sampled with `density` points per unit area, then points that
    no camera could see are removed: points inside or on another box (contact
    faces) and, if floor_z is given, points on the floor plane z = floor_z
    (bottom faces of boxes standing on it; the floor itself is not sampled).
    Adds Gaussian noise and uniform outliers.
    Returns (points (N,3), true box label of each point (N,), -1 for outliers)."""
    P, L = [], []
    for k, c in enumerate(cuboids):
        n = int(density * c.face_areas().sum())
        pts, _ = sample_cuboid_surface(c, n, rng)
        hidden = np.zeros(n, bool)
        for m, other in enumerate(cuboids):
            if m != k:
                hidden |= (
                    other.signed_distance(pts) < 1e-4
                )  # inside or touching another box
        P.append(pts[~hidden])
        L.append(np.full((~hidden).sum(), k))
    P, L = np.vstack(P), np.concatenate(L)
    if floor_z is not None:
        keep = P[:, 2] > floor_z + 1e-4
        P, L = P[keep], L[keep]
    P = P + rng.normal(0.0, noise_sigma, P.shape)
    n_out = int(outlier_fraction * len(P))
    if n_out:
        P = np.vstack([P, rng.uniform(P.min(0), P.max(0), (n_out, 3))])
        L = np.concatenate([L, -np.ones(n_out, int)])
    return P, L


def _intersects(a: Cuboid, b: Cuboid) -> bool:
    """Do two boxes share volume (beyond touching)? Tested on a 7x7x7 grid in each."""
    g = np.linspace(-0.98, 0.98, 7)
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return bool(
        np.any(b.signed_distance(a.to_world(G * a.half_extents)) < -1e-4)
        or np.any(a.signed_distance(b.to_world(G * b.half_extents)) < -1e-4)
    )


def random_cluster(
    rng: np.random.Generator,
    n_boxes: int,
    base_half=(0.10, 0.25),
    other_half=(0.06, 0.15),
    max_tries: int = 500,
) -> list:
    """A random cluster of touching boxes standing on the floor z = 0.

    A base box (half sides uniform in base_half, any rotation about the vertical),
    then boxes resting against a side of a box that stands on the floor, or on top
    of any box (turned by up to 45 degrees), with half sides uniform in other_half.
    New boxes never interpenetrate earlier ones. With the defaults, edges are
    12-50 cm. May return fewer than n_boxes if no free place is found."""
    h = rng.uniform(*base_half, 3)
    boxes = [Cuboid.from_rotvec([0, 0, h[2]], [0, 0, rng.uniform(-np.pi, np.pi)], h)]
    tries = 0
    while len(boxes) < n_boxes and tries < max_tries:
        tries += 1
        parent = boxes[rng.integers(len(boxes))]
        face = int(rng.choice([0, 1, 2, 3, 4]))
        hn = rng.uniform(*other_half, 3)
        if face == 4:  # on top, turned about the vertical
            off = rng.uniform(-0.5, 0.5, 2) * parent.half_extents[:2]
            box = place_on_face(
                parent, 4, hn, spin_deg=rng.uniform(-45, 45), offset=tuple(off)
            )
        else:  # against a side, standing on the floor
            if parent.center[2] - parent.half_extents[2] > 1e-6:
                continue  # parent is not on the floor
            j = face // 2
            a = [l for l in range(3) if l != j][0]  # the horizontal in-face axis
            off_a = rng.uniform(-0.6, 0.6) * parent.half_extents[a]
            off_z = hn[2] - parent.half_extents[2]
            box = place_on_face(parent, face, hn, offset=(off_a, off_z))
        if any(_intersects(box, other) for other in boxes):
            continue
        boxes.append(box)
    return boxes
