"""Generalised Lloyd iteration: alternate (assign points) <-> (refit boxes).

Like k-means, but each cluster is a cuboid instead of a centroid:

    repeat
      1. ASSIGN   each point to its cheapest (cuboid, face), or outlier   (assignment.py)
      2. DROP     cuboids that explain fewer than min_box_points points
      3. REFIT    every cuboid to its own points                          (optimization.py)

Annealing
---------
A rough initial box may be off by more than the noise, so its points would
all look like outliers. The first iterations therefore use an inflated noise
scale that decays geometrically to the true one:

    sigma_it = sigma * max(1, anneal_start * anneal_decay^it)     (3.0, 1.8, 1.08, 1, 1, ...)

The objective J (assignment.py) is always evaluated with the TRUE sigma, so
iterations are comparable, and the best solution seen is the one returned.

Stopping (once sigma_it = sigma)
--------------------------------
  * fewer than label_change_tol of the points change box AND no parameter moved
    more than param_change_tol * sigma, or
  * J improved by less than stall_rel_tol for stall_patience iterations in a row
    (guards against small oscillations), or
  * max_iter iterations.
"""

from __future__ import annotations

import numpy as np

from ..params import SegmentationParams
from ..results import Assignment, LloydResult, Snapshot
from .assignment import assign_points, objective
from .cuboid import Cuboid
from .optimization import optimize_cuboid


def _param_change(old: Cuboid, new: Cuboid) -> float:
    """Largest movement between two boxes: centre shift, half-extent change, or
    rotation angle times the largest half-extent (displacement of a corner)."""
    ang = np.arccos(np.clip((np.trace(old.rotation.T @ new.rotation) - 1) / 2, -1, 1))
    return max(
        np.abs(old.center - new.center).max(),
        np.abs(old.half_extents - new.half_extents).max(),
        ang * new.half_extents.max(),
    )


def generalized_lloyd(
    points,
    cuboids,
    normals=None,
    *,
    sigma: float,
    spacing: float,
    params: SegmentationParams | None = None,
    stage: str = "lloyd",
) -> LloydResult:
    """Run the iteration from the given cuboids. `stage` only labels the history."""
    p = params or SegmentationParams()
    akw = dict(normal_weight=p.normal_weight, outlier_cost=p.outlier_cost)
    cur = [c.copy() for c in cuboids]
    history, best = [], None
    prev_labels, converged, it = None, False, 0
    stall, best_J, last_change = 0, np.inf, np.inf

    for it in range(p.max_iter):
        s_it = sigma * max(1.0, p.anneal_start * p.anneal_decay**it)
        asg = assign_points(points, cur, normals, sigma=s_it, **akw)

        counts = asg.counts(len(cur))
        if len(cur) and np.any(counts < p.min_box_points):
            cur = [c for c, n in zip(cur, counts) if n >= p.min_box_points]
            asg = assign_points(points, cur, normals, sigma=s_it, **akw)

        true_asg = (
            asg
            if s_it == sigma
            else assign_points(points, cur, normals, sigma=sigma, **akw)
        )
        J = objective(true_asg, len(cur), p.penalty_per_box)
        history.append(
            Snapshot(
                stage,
                it,
                [c.copy() for c in cur],
                asg.labels.copy(),
                asg.faces.copy(),
                J,
                s_it,
            )
        )
        if s_it == sigma and (best is None or J < best[0] - 1e-9):
            best = (J, [c.copy() for c in cur])

        if not cur:
            break
        if s_it == sigma:
            if (
                prev_labels is not None
                and np.mean(prev_labels != asg.labels) < p.label_change_tol
                and last_change < p.param_change_tol * sigma
            ):
                converged = True
                break
            stall = 0 if J < best_J * (1 - p.stall_rel_tol) else stall + 1
            best_J = min(best_J, J)
            if stall >= p.stall_patience:
                converged = True
                break
        prev_labels = asg.labels.copy()

        new = []
        for k, c in enumerate(cur):
            m = asg.labels == k
            new.append(
                optimize_cuboid(
                    c,
                    points[m],
                    asg.faces[m],
                    sigma=s_it,
                    spacing=spacing,
                    normals=normals[m] if normals is not None else None,
                    other_points=points[(asg.labels >= 0) & ~m],
                    params=p,
                )
            )
        last_change = max((_param_change(o, n) for o, n in zip(cur, new)), default=0.0)
        cur = new

    cubs = best[1] if best is not None else cur  # best is None only if max_iter is tiny
    asg = assign_points(
        points, cubs, normals, sigma=sigma, **akw
    )  # also refreshes face_support
    return LloydResult(
        cubs,
        asg,
        objective(asg, len(cubs), p.penalty_per_box),
        it + 1,
        converged,
        history,
    )
