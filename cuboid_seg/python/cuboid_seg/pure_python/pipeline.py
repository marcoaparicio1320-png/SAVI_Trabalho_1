"""The full pipeline:  result = segment_cuboids(points)

Input: one foreground cluster (one box, or a group of touching boxes) as an
(N, 3) array, possibly merged from several viewpoints and noisy, without
normals or colours.

Steps
-----
1. Scales: point spacing and surface noise sigma (preprocessing.py).
2. PCA normals and curvature (preprocessing.py).
3. Planar patches by region growing (patches.py).
4. Initial boxes from pairs/triples of perpendicular patches + model selection
   (initialization.py).
5. Generalised Lloyd iteration: assign points <-> refit boxes (lloyd.py).
6. Number of boxes (estimate_number_of_boxes), repeated until nothing changes:
     ADD    look for planar patches among the points no box explains, build
            candidates using them, try the best one;
     MERGE  replace two parallel boxes (typically one box split in two pieces)
            by the box enclosing both;
     PRUNE  remove the box whose removal lowers J the most.
   Each change is kept only if it lowers the objective

       J = sum_i min(cost_i, c_out) + beta * n_boxes      (assignment.py),

   so a box is worth adding only if it explains about min_box_points points
   that would otherwise be outliers (beta = c_out * min_box_points).
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from .assignment import assign_points, objective
from .cuboid import Cuboid
from .initialization import (
    Candidate,
    candidate_from_single_patch,
    count_inside,
    generate_candidates,
    initialize_cuboids,
    select_candidates,
    volume_overlap,
)
from ..params import SegmentationParams
from ..results import LloydResult, SegmentationResult
from .lloyd import generalized_lloyd
from .patches import extract_planar_patches
from .preprocessing import (
    LocalGeometry,
    estimate_noise,
    estimate_normals,
    estimate_spacing,
    surface_mask,
)


# ----------------------------------------------------------------------------------------
# Helpers for merging two boxes
# ----------------------------------------------------------------------------------------
def _box_symmetries():
    """The 24 signed permutation matrices with det +1: a box (R, h) is the same
    box as (R @ P, |P|^T h) for each of them."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            P = np.zeros((3, 3))
            P[list(perm), range(3)] = signs
            if np.linalg.det(P) > 0:
                mats.append(P)
    return mats


_SYMMETRIES = _box_symmetries()


def symmetric_angle_deg(a: Cuboid, b: Cuboid) -> float:
    """Rotation angle between two box frames, modulo the box symmetries:
    min over P of arccos((trace(Ra^T Rb P) - 1) / 2)."""
    cos = [(np.trace(a.rotation.T @ b.rotation @ P) - 1) / 2 for P in _SYMMETRIES]
    return float(np.degrees(np.arccos(np.clip(max(cos), -1, 1))))


def merged_box(a: Cuboid, b: Cuboid) -> Cuboid:
    """Smallest box, in the frame of the larger of the two, containing both."""
    ref = a if a.volume() >= b.volume() else b
    Q = ref.to_local(np.vstack([a.corners(), b.corners()]))
    lo, hi = Q.min(0), Q.max(0)
    return Cuboid(ref.to_world((lo + hi) / 2)[0], ref.rotation, (hi - lo) / 2)


def box_gap(a: Cuboid, b: Cuboid, n: int = 7) -> float:
    """Approximate distance between two boxes (0 if touching or overlapping):
    smallest signed distance to b of an n x n grid on each face of a."""
    g = np.linspace(-1, 1, n)
    U, V = np.meshgrid(g, g)
    pts = []
    for j in range(3):
        for s in (-1, 1):
            q = np.zeros((n * n, 3))
            q[:, j] = s
            o = [l for l in range(3) if l != j]
            q[:, o[0]] = U.ravel()
            q[:, o[1]] = V.ravel()
            pts.append(q)
    return float(
        max(b.signed_distance(a.to_world(np.vstack(pts) * a.half_extents)).min(), 0.0)
    )


# ----------------------------------------------------------------------------------------
# Number of boxes: add / merge / prune
# ----------------------------------------------------------------------------------------
def _try_add(
    points,
    normals,
    best: LloydResult,
    patches,
    geom,
    *,
    sigma,
    spacing,
    p,
    evidence,
    rnd,
    log,
):
    """Look for planar structure among the unexplained points and try the best
    new box built from it. Returns the improved result, or None."""
    out = best.assignment.labels < 0
    if out.sum() < p.min_box_points:
        return None
    new_patches, _ = extract_planar_patches(
        points, geom, sigma=sigma, spacing=spacing, params=p, mask=out
    )
    if not new_patches:
        return None
    all_patches = list(patches) + new_patches
    new_ids = set(range(len(patches), len(all_patches)))
    cands = generate_candidates(
        points, all_patches, spacing=spacing, sigma=sigma, params=p, require_new=new_ids
    )
    out_idx = np.flatnonzero(out)
    for i, patch in enumerate(new_patches):  # one-face hypotheses
        box = candidate_from_single_patch(
            points, patch, out_idx, spacing=spacing, sigma=sigma, params=p
        )
        if box is not None:
            cands.append(Candidate(box, (len(patches) + i,)))
    chosen, _ = select_candidates(
        points,
        normals,
        cands,
        sigma=sigma,
        spacing=spacing,
        params=p,
        current_costs=best.assignment.costs,
        existing=best.cuboids,
        max_boxes=1,
        evidence=evidence,
    )
    if not chosen:
        return None
    trial = generalized_lloyd(
        points,
        best.cuboids + [chosen[0].cuboid],
        normals,
        sigma=sigma,
        spacing=spacing,
        params=p,
        stage=f"add{rnd}",
    )
    if trial.objective < best.objective - 1e-6:
        log.append(
            f"round {rnd}: added a box (J {best.objective:.0f} -> {trial.objective:.0f})"
        )
        return trial
    log.append(
        f"round {rnd}: candidate box rejected (J would be {trial.objective:.0f})"
    )
    return None


def _try_merge(
    points, normals, best: LloydResult, *, sigma, spacing, p, evidence, rnd, log
):
    """Replace two parallel, nearby boxes by the box enclosing both, if that box
    overlaps no other box, contains no surface points and lowers J.
    Returns the improved result, or None."""
    akw = dict(normal_weight=p.normal_weight, outlier_cost=p.outlier_cost)
    depth = 3 * sigma + 2 * spacing
    boxes = best.cuboids
    for a, b in itertools.combinations(range(len(boxes)), 2):
        A, B = boxes[a], boxes[b]
        size = max(A.dimensions.max(), B.dimensions.max())
        if (
            symmetric_angle_deg(A, B) > p.merge_angle_deg
            or box_gap(A, B) > p.merge_max_gap * size
        ):
            continue
        M = merged_box(A, B)
        rest = [c for i, c in enumerate(boxes) if i not in (a, b)]
        n_explained = int(
            np.sum((best.assignment.labels == a) | (best.assignment.labels == b))
        )
        if count_inside(
            M, evidence, depth
        ) > p.max_violation_fraction * n_explained or any(
            volume_overlap(M, c, depth) > p.max_overlap for c in rest
        ):
            continue
        quick = assign_points(points, rest + [M], normals, sigma=sigma, **akw)
        if (
            objective(quick, len(rest) + 1, p.penalty_per_box)
            > best.objective + p.penalty_per_box
        ):
            continue  # hopeless: skip the Lloyd run
        trial = generalized_lloyd(
            points,
            rest + [M],
            normals,
            sigma=sigma,
            spacing=spacing,
            params=p,
            stage=f"merge{rnd}",
        )
        if trial.objective < best.objective - 1e-6:
            log.append(
                f"round {rnd}: merged boxes {a} and {b} "
                f"(J {best.objective:.0f} -> {trial.objective:.0f})"
            )
            return trial
    return None


def _try_prune(points, normals, best: LloydResult, *, sigma, spacing, p, rnd, log):
    """Remove the box whose removal lowers J the most (if any does)."""
    if len(best.cuboids) < 2:
        return None
    akw = dict(normal_weight=p.normal_weight, outlier_cost=p.outlier_cost)
    Js = []
    for k in range(len(best.cuboids)):
        rest = best.cuboids[:k] + best.cuboids[k + 1 :]
        Js.append(
            objective(
                assign_points(points, rest, normals, sigma=sigma, **akw),
                len(rest),
                p.penalty_per_box,
            )
        )
    k = int(np.argmin(Js))
    if Js[k] >= best.objective - 1e-6:
        return None
    trial = generalized_lloyd(
        points,
        best.cuboids[:k] + best.cuboids[k + 1 :],
        normals,
        sigma=sigma,
        spacing=spacing,
        params=p,
        stage=f"prune{rnd}",
    )
    log.append(
        f"round {rnd}: removed box {k} (J {best.objective:.0f} -> {trial.objective:.0f})"
    )
    return trial


def estimate_number_of_boxes(
    points,
    normals,
    lloyd: LloydResult,
    patches,
    geom: LocalGeometry,
    *,
    sigma,
    spacing,
    params: SegmentationParams,
    evidence,
    history: list,
    log: list,
) -> LloydResult:
    """Rounds of ADD, then MERGE (a successful merge starts a new round), then
    PRUNE, until a round changes nothing or max_add_rounds is reached."""
    p = params
    best = lloyd
    for rnd in range(1, p.max_add_rounds + 1):
        changed = False
        trial = _try_add(
            points,
            normals,
            best,
            patches,
            geom,
            sigma=sigma,
            spacing=spacing,
            p=p,
            evidence=evidence,
            rnd=rnd,
            log=log,
        )
        if trial is not None:
            history.extend(trial.history)
            best, changed = trial, True
        trial = _try_merge(
            points,
            normals,
            best,
            sigma=sigma,
            spacing=spacing,
            p=p,
            evidence=evidence,
            rnd=rnd,
            log=log,
        )
        if trial is not None:
            history.extend(trial.history)
            best = trial
            continue
        trial = _try_prune(
            points, normals, best, sigma=sigma, spacing=spacing, p=p, rnd=rnd, log=log
        )
        if trial is not None:
            history.extend(trial.history)
            best, changed = trial, True
        if not changed:
            break
    return best


# ----------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------
def segment_cuboids(
    points: np.ndarray, params: SegmentationParams | None = None, verbose: bool = False
) -> SegmentationResult:
    """Segment one foreground point cluster into cuboids.

    points  : (N, 3) float array (any units)
    params  : SegmentationParams; the defaults adapt to the data's scale
    verbose : print the steps at the end (they are always in result.log)

    Returns a SegmentationResult: result.cuboids (centre, rotation, half-extents
    of each box) and result.labels (box of each point, -1 = outlier).
    """
    p = params or SegmentationParams()
    points = np.asarray(points, float)
    log: list = []
    timings: dict = {}
    clock = [time.perf_counter()]

    def lap(stage):  # wall-clock seconds of each stage, like the Rust library
        now = time.perf_counter()
        timings[stage] = now - clock[0]
        clock[0] = now

    spacing = p.spacing or estimate_spacing(points, seed=p.seed)
    geom = estimate_normals(points, k=p.knn_normals)
    sigma = p.sigma or max(
        estimate_noise(geom, p.knn_normals), p.sigma_floor_spacing * spacing
    )
    normals = geom.normals
    evidence = points[
        surface_mask(points, spacing)
    ]  # dense surface points, for "inside" tests
    log.append(f"{len(points)} points, spacing {spacing:.4g}, sigma {sigma:.4g}")
    lap("preprocessing")

    patches, patch_labels = extract_planar_patches(
        points, geom, sigma=sigma, spacing=spacing, params=p
    )
    lap("patches")
    init = initialize_cuboids(
        points,
        normals,
        patches,
        sigma=sigma,
        spacing=spacing,
        params=p,
        evidence=evidence,
    )
    log.append(f"{len(patches)} planar patches -> {len(init)} initial boxes")
    lap("initialization")

    history: list = []
    res = generalized_lloyd(
        points, init, normals, sigma=sigma, spacing=spacing, params=p, stage="init"
    )
    history.extend(res.history)
    log.append(
        f"Lloyd: {res.n_iter} iterations, J = {res.objective:.0f}, "
        f"{len(res.cuboids)} boxes, {res.assignment.n_outliers} outliers"
    )
    lap("lloyd")

    res = estimate_number_of_boxes(
        points,
        normals,
        res,
        patches,
        geom,
        sigma=sigma,
        spacing=spacing,
        params=p,
        evidence=evidence,
        history=history,
        log=log,
    )
    for k, c in enumerate(res.cuboids):
        c.label = k
    log.append(
        f"final: {len(res.cuboids)} boxes, {res.assignment.n_outliers} outliers, "
        f"J = {res.objective:.0f}"
    )
    lap("number_of_boxes")
    if verbose:
        print("\n".join(log))
    return SegmentationResult(
        res.cuboids,
        res.assignment.labels,
        res.assignment.faces,
        res.objective,
        sigma,
        spacing,
        normals,
        patches,
        patch_labels,
        init,
        history,
        log,
        timings=timings,
        backend="python",
        threads=1,
    )
