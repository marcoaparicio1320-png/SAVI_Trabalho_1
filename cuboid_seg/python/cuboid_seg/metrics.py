"""Error measures between a segmentation and the ground truth (or another segmentation).

    label_accuracy(true, pred)            fraction of box points in the right box
    match_boxes(true_boxes, pred_boxes)   one-to-one matching by centre distance
    box_errors(true_box, pred_box)        centre / size / rotation error of one pair
    compare_boxes(true_boxes, pred_boxes) all of the above, summarised

Rotation errors are measured modulo the 24 symmetries of a box (a box rotated
by 90 degrees about one of its axes, with its sides relabelled, is the same box),
and size errors compare the sorted side lengths after aligning the axes.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import Cuboid


def _symmetries():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            P = np.zeros((3, 3))
            P[list(perm), range(3)] = signs
            if np.linalg.det(P) > 0:
                mats.append(P)
    return mats


_SYMMETRIES = _symmetries()


def label_accuracy(true: np.ndarray, pred: np.ndarray) -> float:
    """Fraction of box points (true >= 0) whose predicted box matches, with the
    best one-to-one matching between true and predicted boxes."""
    true, pred = np.asarray(true), np.asarray(pred)
    g, p = np.unique(true[true >= 0]), np.unique(pred[pred >= 0])
    if len(g) == 0:
        return 1.0
    if len(p) == 0:
        return 0.0
    M = np.array([[np.sum((true == a) & (pred == b)) for b in p] for a in g])
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / np.sum(true >= 0))


def label_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of ALL points (outliers included) with the same label in two
    segmentations, after the best one-to-one renaming of b's boxes."""
    a, b = np.asarray(a), np.asarray(b)
    ga, gb = np.unique(a[a >= 0]), np.unique(b[b >= 0])
    mapping = {-1: -1}
    if len(ga) and len(gb):
        M = np.array([[np.sum((a == x) & (b == y)) for y in gb] for x in ga])
        r, c = linear_sum_assignment(-M)
        mapping.update({int(gb[j]): int(ga[i]) for i, j in zip(r, c)})
    renamed = np.array([mapping.get(int(v), -2) for v in b])
    return float(np.mean(renamed == a))


def rotation_error_deg(a: Cuboid, b: Cuboid) -> tuple[float, np.ndarray]:
    """Smallest rotation angle between the two box frames over the box symmetries,
    and the symmetry P achieving it (b's frame b.R @ P is aligned with a.R)."""
    best, best_P = -2.0, np.eye(3)
    for P in _SYMMETRIES:
        c = (np.trace(a.rotation.T @ b.rotation @ P) - 1) / 2
        if c > best:
            best, best_P = c, P
    return float(np.degrees(np.arccos(np.clip(best, -1, 1)))), best_P


def box_errors(true: Cuboid, pred: Cuboid) -> dict:
    """Centre distance, largest side-length error (axes aligned) and rotation error."""
    ang, P = rotation_error_deg(true, pred)
    pred_h_aligned = np.abs(P).T @ pred.half_extents
    return {
        "center_error": float(np.linalg.norm(true.center - pred.center)),
        "size_error": float(np.max(np.abs(2 * true.half_extents - 2 * pred_h_aligned))),
        "rotation_error_deg": ang,
        "iou_proxy": float(
            min(true.volume(), pred.volume()) / max(true.volume(), pred.volume())
        ),
    }


def match_boxes(true_boxes, pred_boxes) -> list[tuple[int, int]]:
    """One-to-one matching of boxes by centre distance (Hungarian)."""
    if not true_boxes or not pred_boxes:
        return []
    D = np.array(
        [[np.linalg.norm(t.center - p.center) for p in pred_boxes] for t in true_boxes]
    )
    r, c = linear_sum_assignment(D)
    return list(zip(r.tolist(), c.tolist()))


def compare_boxes(true_boxes, pred_boxes) -> dict:
    """Summary of box errors: worst centre / size / rotation error over matched pairs,
    plus how many boxes are missing or extra."""
    pairs = match_boxes(true_boxes, pred_boxes)
    errs = [box_errors(true_boxes[i], pred_boxes[j]) for i, j in pairs]
    out = {
        "n_true": len(true_boxes),
        "n_pred": len(pred_boxes),
        "count_ok": len(true_boxes) == len(pred_boxes),
        "pairs": errs,
    }
    for key in ("center_error", "size_error", "rotation_error_deg"):
        out["max_" + key] = max((e[key] for e in errs), default=float("nan"))
    return out
