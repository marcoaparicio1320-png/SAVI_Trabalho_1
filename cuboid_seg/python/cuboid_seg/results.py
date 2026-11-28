"""Result containers shared by both implementations (Rust and pure Python).

They only hold data. The cuboids they contain are `cuboid_seg.Cuboid` (Rust)
objects when produced by the Rust library, and `cuboid_seg.pure_python.Cuboid`
objects when produced by the pure-Python sub-library; both classes have the same
attributes and methods, so the rest of the package (visualization, metrics)
works with either.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Assignment:
    """Cheapest (cuboid, face) of every point (see assignment.py / assignment.rs)."""

    labels: np.ndarray  # (N,) cuboid index, -1 = outlier
    faces: np.ndarray  # (N,) face index 0..5, -1 = outlier
    costs: np.ndarray  # (N,) cost actually paid (<= c_out)
    face_support: np.ndarray  # (K,6) number of points on each face

    @property
    def n_outliers(self) -> int:
        return int(np.sum(self.labels < 0))

    def counts(self, K: int) -> np.ndarray:
        """Number of points of each of the K boxes."""
        return np.bincount(self.labels[self.labels >= 0], minlength=K)


@dataclass
class Patch:
    """A planar patch found by region growing."""

    indices: np.ndarray  # indices of its points
    normal: np.ndarray  # unit plane normal (arbitrary sign)
    centroid: np.ndarray
    rms: float  # RMS point-to-plane distance

    @property
    def size(self) -> int:
        return len(self.indices)


@dataclass
class Snapshot:
    """State at the START of a Lloyd iteration: the cuboids and the assignment they produce."""

    stage: str
    iteration: int
    cuboids: list
    labels: np.ndarray
    faces: np.ndarray
    objective: float
    sigma_used: float


@dataclass
class LloydResult:
    cuboids: list
    assignment: Assignment
    objective: float
    n_iter: int
    converged: bool
    history: list = field(default_factory=list)


@dataclass
class SegmentationResult:
    cuboids: list  # fitted Cuboid objects (cuboid.label = its index)
    labels: np.ndarray  # (N,) box index of each point, -1 = outlier
    faces: np.ndarray  # (N,) face index 0..5 of each point, -1 = outlier
    objective: float  # final J
    sigma: float  # noise scale used
    spacing: float  # point spacing used
    normals: np.ndarray  # (N,3) PCA normals (arbitrary sign)
    patches: list  # planar patches of the initialisation
    patch_labels: np.ndarray  # (N,) patch index of each point, -1 = none
    initial_cuboids: list  # boxes chosen by the initialisation (before Lloyd)
    history: list = field(
        default_factory=list
    )  # Lloyd snapshots of all rounds, in order
    log: list = field(default_factory=list)  # the steps, in words
    timings: dict = field(default_factory=dict)  # wall-clock seconds of each stage
    backend: str = ""  # "rust" or "python"
    threads: int = 1  # worker threads used (Rust)

    @property
    def n_boxes(self) -> int:
        return len(self.cuboids)

    def points_of(self, k: int) -> np.ndarray:
        """Indices of the points assigned to box k."""
        return np.flatnonzero(self.labels == k)

    @property
    def total_seconds(self) -> float:
        return float(sum(self.timings.values()))
