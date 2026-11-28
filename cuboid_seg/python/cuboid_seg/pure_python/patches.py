"""Planar patches by region growing.

Seeds are the flattest points (lowest PCA curvature, see preprocessing.py).
A region grows over the k-nearest-neighbour graph and accepts a neighbour p if

    |n_p . n_region| >= cos(patch_angle_deg)                 (similar normal; sign-free)
    |(p - c_region) . n_region| <= max(3 sigma, spacing / 2)  (close to the region's plane)

where (n_region, c_region) is the region's plane, refitted by PCA every time
the region grows by a factor ~1.6. High-curvature points (edges, corners) may
join a region but do not propagate it, so regions stop at box edges.

Patches only propose candidate FACES. Nothing here decides which box a patch
belongs to; a patch may even span two boxes (coplanar faces of touching boxes).
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from ..params import SegmentationParams
from ..results import Patch
from .preprocessing import LocalGeometry


def fit_plane(P: np.ndarray):
    """Least-squares plane through P: centroid c, normal = eigenvector of the
    smallest covariance eigenvalue, RMS residual = sqrt(that eigenvalue)."""
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    return V[:, 0], c, float(np.sqrt(max(w[0], 0.0)))


def extract_planar_patches(
    points,
    geom: LocalGeometry,
    *,
    sigma: float,
    spacing: float,
    params: SegmentationParams | None = None,
    mask: np.ndarray | None = None,
):
    """Return (patches, patch_labels): patch_labels[i] is the patch of point i, or -1.
    `mask` restricts the search to a subset of the points (used to look for
    planes among the points no box explains yet)."""
    p = params or SegmentationParams()
    N = len(points)
    n_pts, nbr = geom.normals, geom.neighbors
    active = np.ones(N, bool) if mask is None else np.asarray(mask, bool)
    labels = np.where(active, -1, -2)  # -1 = free, -2 = not allowed, >= 0 = patch id
    if not active.any():
        return [], np.full(N, -1)
    curv_a = geom.curvature[active]
    seed_ok = active & (geom.curvature <= np.percentile(curv_a, p.seed_curvature_pct))
    grow_ok = geom.curvature <= np.percentile(curv_a, p.grow_curvature_pct)
    cos_th = np.cos(np.deg2rad(p.patch_angle_deg))
    dist_th = max(p.patch_dist_sigmas * sigma, 0.5 * spacing)
    tried = np.zeros(N, bool)  # seeds whose region was too small

    patches = []
    for s in np.argsort(geom.curvature):  # flattest points first
        if not seed_ok[s] or labels[s] != -1 or tried[s]:
            continue
        rid = len(patches)
        labels[s] = rid
        members = [s]
        queue = deque([s])
        n_ref, c_ref = n_pts[s], points[s]
        next_refit = 10
        while queue:  # breadth-first growth
            i = queue.popleft()
            if (
                i != s and not grow_ok[i]
            ):  # edge/corner point: joins, does not propagate
                continue
            nb = nbr[i]
            nb = nb[labels[nb] == -1]
            if nb.size == 0:
                continue
            ok = (np.abs(n_pts[nb] @ n_ref) >= cos_th) & (
                np.abs((points[nb] - c_ref) @ n_ref) <= dist_th
            )
            nb = nb[ok]
            labels[nb] = rid
            members.extend(nb.tolist())
            queue.extend(nb.tolist())
            if len(members) >= next_refit:  # refit the region's plane
                n_new, c_ref, _ = fit_plane(points[members])
                n_ref = n_new if n_new @ n_ref >= 0 else -n_new
                next_refit = int(next_refit * 1.6) + 1
        members = np.asarray(members)
        if len(members) < p.min_patch_points:  # too small: free its points again
            labels[members] = -1
            tried[members] = True
            continue
        patches.append(Patch(members, *fit_plane(points[members])))

    labels[labels < 0] = -1
    return patches, labels


def patch_diameter(points, patch: Patch) -> float:
    """Robust size of a patch: length of the 1%-99% bounding-box diagonal."""
    X = points[patch.indices]
    return float(np.linalg.norm(np.percentile(X, 99, 0) - np.percentile(X, 1, 0)))


def patch_distances(points, patches, max_query: int = 800, seed: int = 0):
    """(P,P) approximate minimum distance between the point sets of two patches
    (each patch is queried with a random subsample of at most max_query points)."""
    rng = np.random.default_rng(seed)
    P = len(patches)
    D = np.zeros((P, P))
    trees = [cKDTree(points[pt.indices]) for pt in patches]
    samples = []
    for pt in patches:
        idx = pt.indices
        if len(idx) > max_query:
            idx = rng.choice(idx, max_query, replace=False)
        samples.append(points[idx])
    for a in range(P):
        for b in range(a + 1, P):
            d, _ = trees[a].query(samples[b], k=1)
            D[a, b] = D[b, a] = d.min()
    return D
