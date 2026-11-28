"""All tunable parameters in one place.

Distances are expressed RELATIVE to two scales measured from the data, so the
defaults work whatever the units (m, mm, ...):

    spacing : typical distance between neighbouring points
    sigma   : surface noise (std of the point-to-plane distance)

Both are estimated automatically unless you set them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SegmentationParams:
    # --- scales (None = estimate from the data) ---------------------------------
    spacing: float | None = None
    sigma: float | None = None
    sigma_floor_spacing: float = 0.25  # sigma >= this * spacing (for noise-free data)

    # --- normals ------------------------------------------------------------------
    knn_normals: int = 20  # neighbours for PCA normals and curvature

    # --- planar patches (region growing) ------------------------------------------
    patch_angle_deg: float = (
        12.0  # max angle between a point normal and the patch normal
    )
    patch_dist_sigmas: float = 3.0  # max point-to-plane distance, in sigma
    seed_curvature_pct: float = (
        50.0  # seeds: points with curvature below this percentile
    )
    grow_curvature_pct: float = 85.0  # only these points propagate a region
    min_patch_points: int = 40

    # --- cuboid candidates ----------------------------------------------------------
    perpendicular_tol_deg: float = 12.0  # |angle - 90 deg| allowed between two faces
    adjacency_spacings: float = (
        6.0  # patches closer than this * spacing are adjacent ...
    )
    near_fraction: float = 1.0  # ... or closer than this * the larger patch diameter
    extent_percentile: float = (
        0.5  # robust extent of a patch (percent cut on each side)
    )
    max_overlap: float = 0.2  # max volume fraction two boxes may share
    n_starts: int = 15  # multi-start greedy selection
    max_violation_fraction: float = (
        0.05  # points inside a box, relative to the points it explains
    )

    # --- assignment ------------------------------------------------------------------
    normal_weight: float = 4.0  # lambda_n in  d^2/sigma^2 + lambda_n (1 - |n . n_f|)
    outlier_sigmas: float = 3.5  # cost above outlier_sigmas^2 -> outlier

    # --- cuboid optimisation -----------------------------------------------------------
    robust_loss: str = "soft_l1"  # "linear", "huber", "soft_l1" or "cauchy"
    robust_scale: float = 1.5  # in sigma units
    normal_residual_weight: float = 2.0
    tightness_weight: float = 0.3  # keeps unobserved sides at the observed extent
    interior_weight: float = 1.0  # other boxes' points must not lie inside this box
    min_half_extent_spacings: float = 1.0
    max_points_opt: int = 3000  # deterministic subsample per box, for speed
    max_nfev: int = 60

    # --- Lloyd iterations ----------------------------------------------------------------
    max_iter: int = 15
    anneal_start: float = 3.0  # sigma multiplier in the first iteration ...
    anneal_decay: float = 0.6  # ... decaying geometrically to 1
    label_change_tol: float = 0.002  # fraction of points changing label
    param_change_tol: float = 0.25  # in sigma
    stall_rel_tol: float = 1e-3  # stop if J improves less than this (relative) ...
    stall_patience: int = 2  # ... for this many iterations in a row
    min_box_points: int = 150  # boxes with fewer points are removed

    # --- number of boxes (add / merge / prune) ---------------------------------------------
    box_penalty: float | None = None  # None -> outlier_cost * min_box_points
    max_add_rounds: int = 5
    merge_angle_deg: float = (
        4.0  # boxes this parallel (modulo box symmetry) may merge ...
    )
    merge_max_gap: float = 1.0  # ... if their gap <= this * the largest side length

    seed: int = 0  # for the random subsamples of spacing / patch distances

    @property
    def outlier_cost(self) -> float:
        """Cost paid by an outlier: c_out = outlier_sigmas^2."""
        return self.outlier_sigmas**2

    @property
    def penalty_per_box(self) -> float:
        """Model-complexity penalty beta per box (default c_out * min_box_points):
        a new box must explain about min_box_points otherwise-unexplained points."""
        return (
            self.box_penalty
            if self.box_penalty is not None
            else self.outlier_cost * self.min_box_points
        )
