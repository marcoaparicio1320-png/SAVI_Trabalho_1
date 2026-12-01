"""Ground-truth error metrics for oriented 3D boxes.

A box is a 4x4 pose (rotation + translation, box -> world) plus 3 full side lengths.
Error per box = 1 - IoU, where IoU = intersection volume / union volume.
Predicted and ground-truth boxes are paired with the Hungarian algorithm, so the
order in which either list is stored does not matter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from scene_io import GT_FILENAME


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class Box:
    pose: np.ndarray  # 4x4 homogeneous transform (rotation + translation)
    dims: np.ndarray  # (3,) full side lengths along the box's local axes

    def __post_init__(self):
        self.pose = np.asarray(self.pose, dtype=float).reshape(4, 4).copy()
        self.dims = np.asarray(self.dims, dtype=float).reshape(3)
        # Ground-truth files store rotations rounded to a few decimals, so snap R to the
        # nearest true rotation; otherwise the box faces would be very slightly skewed.
        U, _, Vt = np.linalg.svd(self.pose[:3, :3])
        self.pose[:3, :3] = U @ Vt

    @property
    def center(self) -> np.ndarray:
        return self.pose[:3, 3]

    @property
    def volume(self) -> float:
        return float(np.prod(self.dims))

    @property
    def radius(self) -> float:
        """Radius of the bounding sphere (used to skip obviously disjoint pairs)."""
        return 0.5 * float(np.linalg.norm(self.dims))


@dataclass
class Score:
    mean_iou: float
    matches: list[tuple[int, int, float]]  # (pred_idx, gt_idx, iou)
    unmatched_pred: list[int]
    unmatched_gt: list[int]


# --------------------------------------------------------------------------- #
# Loading (adapt to your data)
# --------------------------------------------------------------------------- #
def load_ground_truth(scene: Path) -> list[Box] | None:
    """Return the scene's ground-truth boxes (in the camera0 frame), or None if there are none.

    Expected file: {"cameras": [...], "boxes": [{"T_camera0_box": 4x4,
    "length": .., "width": .., "height": ..}, ...]}

    ASSUMPTION: length / width / height lie along the box's local x / y / z axes.
    """
    path = scene / GT_FILENAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return [
        Box(b["T_camera0_box"], [b["length"], b["width"], b["height"]])
        for b in data.get("boxes", [])
    ]


def _half_extents_of(c):
    for name in ("half_extensions", "half_extents"):
        if hasattr(c, name):
            return np.asarray(getattr(c, name), dtype=float).reshape(3)
    raise AttributeError("cuboid has no half_extensions / half_extents")


def cuboid_to_box(c) -> Box:
    """Convert a Cuboid (centre t, rotation R with the box axes as COLUMNS, half extents h).

    This is the same convention as Box: pose = [R | t], dims = 2 * h.
    """
    R = c.rotation
    R = R.as_matrix() if hasattr(R, "as_matrix") else R  # also accept scipy Rotation
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    pose[:3, 3] = np.asarray(c.center, dtype=float).reshape(3)
    return Box(pose, 2.0 * _half_extents_of(c))


def as_boxes(raw) -> list[Box]:
    """Convert whatever extract_boxes returns into Box objects.

    Accepts Cuboid-like objects (.center, .rotation, .half_extensions), Box objects,
    or (pose, dims) pairs.
    """
    out = []
    for item in raw:
        if isinstance(item, Box):
            out.append(item)
        elif hasattr(item, "center") and hasattr(item, "rotation"):
            out.append(cuboid_to_box(item))
        else:
            out.append(Box(*item))
    return out


# --------------------------------------------------------------------------- #
# Camera poses (T_camera0_camera): estimated by the cloud union vs. ground truth
# --------------------------------------------------------------------------- #
def load_ground_truth_cameras(scene: Path) -> dict[str, np.ndarray] | None:
    """{image name: 4x4 T_camera0_camera} from the ground truth, or None if there is no file."""
    path = scene / GT_FILENAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return {
        c["image"]: np.asarray(c["T_camera0_camera"], dtype=float)
        for c in data.get("cameras", [])
    }


def pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[float, float]:
    """Rotation error (degrees) and translation error (cm, poses in metres) of two 4x4 poses."""
    D = np.linalg.inv(T_ref) @ T_est
    cos = np.clip((np.trace(D[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos))), float(np.linalg.norm(D[:3, 3]) * 100.0)


def camera_errors(names, poses, gt_cameras) -> list[tuple[str, float, float]]:
    """(image name, rotation error deg, translation error cm) for every camera in the ground truth."""
    return [
        (name, *pose_error(np.asarray(T, dtype=float), gt_cameras[name]))
        for name, T in zip(names, poses)
        if name in gt_cameras
    ]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _halfspaces(box: Box) -> tuple[np.ndarray, np.ndarray]:
    """Describe the box as {x : A @ x <= c}."""
    R = box.pose[:3, :3]
    A = np.vstack([R.T, -R.T])  # rows are +/- the box's local axes
    c = np.concatenate([box.dims / 2, box.dims / 2]) + A @ box.center
    return A, c


def intersection_volume(a: Box, b: Box) -> float:
    if np.linalg.norm(a.center - b.center) > a.radius + b.radius:
        return 0.0

    A1, c1 = _halfspaces(a)
    A2, c2 = _halfspaces(b)
    A, c = np.vstack([A1, A2]), np.concatenate([c1, c2])

    # Chebyshev centre: the deepest interior point of the intersection (needed by qhull).
    norms = np.linalg.norm(A, axis=1)
    res = linprog(
        c=[0, 0, 0, -1],
        A_ub=np.hstack([A, norms[:, None]]),
        b_ub=c,
        bounds=[(None, None)] * 3 + [(0, None)],
        method="highs",
    )
    if not res.success or res.x[3] < 1e-9:
        return 0.0  # empty, or boxes only touch

    try:
        hs = HalfspaceIntersection(np.hstack([A, -c[:, None]]), res.x[:3])
        return float(ConvexHull(hs.intersections).volume)
    except QhullError:
        return 0.0


def box_iou(a: Box, b: Box) -> float:
    inter = intersection_volume(a, b)
    union = a.volume + b.volume - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_boxes(pred: list[Box], gt: list[Box]) -> Score:
    """Pair boxes optimally, then average IoU.

    Unmatched boxes (extra predictions or missed ground truth) count as IoU 0,
    so the mean xis taken over max(len(pred), len(gt)).
    """
    n_total = max(len(pred), len(gt))
    if n_total == 0:
        return Score(float("nan"), [], [], [])
    if not pred or not gt:
        return Score(0.0, [], list(range(len(pred))), list(range(len(gt))))

    iou = np.array([[box_iou(p, g) for g in gt] for p in pred])
    rows, cols = linear_sum_assignment(-iou)  # maximise total IoU

    matches = [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols)]
    unmatched_pred = sorted(set(range(len(pred))) - {m[0] for m in matches})
    unmatched_gt = sorted(set(range(len(gt))) - {m[1] for m in matches})
    mean = sum(m[2] for m in matches) / n_total
    return Score(mean, matches, unmatched_pred, unmatched_gt)
