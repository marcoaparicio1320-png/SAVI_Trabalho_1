"""Data scales, PCA normals and curvature.

PCA of a neighbourhood
----------------------
For each point, take its k nearest neighbours x_1..x_k, their mean m and the
covariance  C = (1/k) sum_i (x_i - m)(x_i - m)^T  with eigenvalues
l0 <= l1 <= l2 and eigenvectors v0, v1, v2. Then

    normal      n = v0                      (direction of least spread)
    curvature   c = l0 / (l0 + l1 + l2)     ("surface variation": 0 on a plane,
                                             up to 1/3 for isotropic scatter)
    local noise     sqrt(l0)                (out-of-plane spread)

PCA cannot tell n from -n. Nothing in the package needs the sign: costs use
|n . n_face| and candidate boxes choose signs from the geometry (convexity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class LocalGeometry:
    normals: np.ndarray  # (N,3) unit normals, arbitrary sign
    curvature: np.ndarray  # (N,) l0 / (l0 + l1 + l2)
    neighbors: (
        np.ndarray
    )  # (N,k) indices of the k nearest neighbours (incl. the point itself)
    local_sigma: np.ndarray  # (N,) sqrt(l0)


def estimate_spacing(points, sample: int = 5000, seed: int = 0) -> float:
    """Typical point spacing: median distance to the nearest neighbour
    (computed on a random subsample of at most `sample` points)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), min(sample, len(points)), replace=False)
    d, _ = cKDTree(points).query(points[idx], k=2)
    return float(np.median(d[:, 1]))


def estimate_normals(points, k: int = 20) -> LocalGeometry:
    """PCA normal, curvature and local noise of every point (see module docstring)."""
    points = np.asarray(points, float)
    _, nbr = cKDTree(points).query(points, k=k)
    X = points[nbr]
    X = X - X.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", X, X) / k
    w, V = np.linalg.eigh(cov)  # eigenvalues in ascending order
    w = np.maximum(w, 0.0)
    curvature = w[:, 0] / np.maximum(w.sum(1), 1e-300)
    return LocalGeometry(V[:, :, 0], curvature, nbr, np.sqrt(w[:, 0]))


def estimate_noise(geom: LocalGeometry, k: int) -> float:
    """Surface noise sigma: median local noise sqrt(l0) over the flattest half of
    the neighbourhoods (so edges and corners do not inflate it). A plane fitted
    to k points absorbs 3 degrees of freedom, hence the factor sqrt(k / (k - 3))."""
    flat = geom.curvature <= np.median(geom.curvature)
    return float(np.median(geom.local_sigma[flat]) * np.sqrt(k / max(k - 3, 1)))


def surface_mask(points, spacing: float, k: int = 6, factor: float = 3.0) -> np.ndarray:
    """True for points on a densely sampled surface (their k-th neighbour is
    within factor * spacing); False for isolated points such as st,ray outliers.
    Only surface points count as evidence that a candidate box is wrong."""
    d, _ = cKDTree(points).query(points, k=k + 1)
    return d[:, k] <= factor * spacing
