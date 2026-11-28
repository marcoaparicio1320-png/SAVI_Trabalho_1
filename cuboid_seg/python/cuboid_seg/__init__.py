"""cuboid_seg: segment a point cloud of (touching) boxes into cuboids.

The algorithm is implemented in Rust (the main library, compiled with maturin /
PyO3 into the extension module `cuboid_seg._core`); this package is its Python API:

    from cuboid_seg import segment_cuboids, SegmentationParams
    result = segment_cuboids(points, SegmentationParams(box_penalty=12.25 * 1000))
    result.cuboids        # Cuboid(center, rotation, half_extents) per box
    result.labels         # (N,) box of each point, -1 = outlier
    result.timings        # seconds per stage

Threads
-------
    segment_cuboids(points, params, threads=4)   # this call only
    cuboid_seg.set_num_threads(4)                # default for all calls (0 = all cores)
    CUBOID_SEG_THREADS=4 python ...              # default, from the environment
Results do not depend on the number of threads.

Sub-library
-----------
`cuboid_seg.pure_python` is the same algorithm in pure Python (NumPy / SciPy), with
the same functions. Use it explicitly (`from cuboid_seg import pure_python`) or
through `segment_cuboids(..., backend="python")`. It works even if the Rust
extension has not been built.

Also in the package (work with both implementations):
    synthetic       synthetic test clouds
    visualization   Matplotlib / Open3D figures
    metrics         errors against ground truth, agreement between two segmentations
"""

from __future__ import annotations

import dataclasses
import json
import os
import warnings

import numpy as np

from .constants import EDGES, FACE_AXES, FACE_NAMES, FACE_SIGNS, N_FACES, face_index
from .params import SegmentationParams
from .results import Assignment, LloydResult, Patch, SegmentationResult, Snapshot

try:
    from . import _core
except (
    ImportError
) as _err:  # extension not built: the pure-Python sub-library still works
    _core = None
    _IMPORT_ERROR = _err
else:
    _IMPORT_ERROR = None

RUST_AVAILABLE = _core is not None
__version__ = _core.__version__ if RUST_AVAILABLE else "0.2.0"


def _require_rust():
    if _core is None:
        raise ImportError(
            "The Rust extension cuboid_seg._core is not built. Install the package with "
            "`pip install .` or `maturin develop --release` (needs Rust), or use the "
            "pure-Python sub-library: cuboid_seg.pure_python / backend='python'. "
            f"(original error: {_IMPORT_ERROR})"
        )


if RUST_AVAILABLE:
    Cuboid = _core.Cuboid
    project_to_rotation = _core.project_to_rotation
else:
    warnings.warn(
        "cuboid_seg: Rust extension not built, cuboid_seg.Cuboid is the pure-Python "
        "class and backend='rust' is unavailable.",
        RuntimeWarning,
        stacklevel=2,
    )
    from .pure_python.cuboid import Cuboid, project_to_rotation  # noqa: F401


def is_rotation(R, atol: float = 1e-8) -> bool:
    R = np.asarray(R, float)
    return (
        R.shape == (3, 3)
        and np.allclose(R.T @ R, np.eye(3), atol=atol)
        and np.isclose(np.linalg.det(R), 1.0, atol=atol)
    )


# ----------------------------------------------------------------------------------------
# Threads
# ----------------------------------------------------------------------------------------
def set_num_threads(n: int | None) -> None:
    """Default number of Rust worker threads (None or 0 = all cores)."""
    _require_rust()
    _core.set_num_threads(int(n or 0))


def get_num_threads() -> int:
    """Number of threads a call without `threads=` uses."""
    return _core.get_num_threads() if RUST_AVAILABLE else 1


def max_threads() -> int:
    """Number of cores available to this process."""
    return _core.max_threads() if RUST_AVAILABLE else (os.cpu_count() or 1)


if RUST_AVAILABLE and os.environ.get("CUBOID_SEG_THREADS"):
    try:
        set_num_threads(int(os.environ["CUBOID_SEG_THREADS"]))
    except ValueError:
        warnings.warn(
            "CUBOID_SEG_THREADS must be an integer; ignored",
            RuntimeWarning,
            stacklevel=2,
        )


# ----------------------------------------------------------------------------------------
# Conversions
# ----------------------------------------------------------------------------------------
def _params_json(params: SegmentationParams | None) -> str:
    d = dataclasses.asdict(params or SegmentationParams())
    d["knn_k"] = d.pop("knn_normals")
    return json.dumps(d)


def _assignment(d: dict) -> Assignment:
    return Assignment(d["labels"], d["faces"], d["costs"], d["face_support"])


def _snapshots(items) -> list:
    return [
        Snapshot(
            s["stage"],
            s["iteration"],
            s["cuboids"],
            s["labels"],
            s["faces"],
            s["objective"],
            s["sigma_used"],
        )
        for s in items
    ]


def _threads_arg(threads):
    return None if threads is None else int(threads)


# ----------------------------------------------------------------------------------------
# API (same functions as cuboid_seg.pure_python, plus `threads=`)
# ----------------------------------------------------------------------------------------
def segment_cuboids(
    points: np.ndarray,
    params: SegmentationParams | None = None,
    verbose: bool = False,
    *,
    backend: str = "rust",
    threads: int | None = None,
    history: bool = True,
) -> SegmentationResult:
    """Segment one foreground point cluster into cuboids.

    points   : (N, 3) array (any units)
    params   : SegmentationParams; the defaults adapt to the data's scale
    verbose  : print the steps at the end (they are always in result.log)
    backend  : "rust" (default) or "python" (the pure-Python sub-library)
    threads  : Rust worker threads for this call (None = get_num_threads())
    history  : keep the Lloyd snapshots in result.history (Rust; False is a bit faster)

    Returns a SegmentationResult: result.cuboids (centre, rotation, half-extents of
    each box) and result.labels (box of each point, -1 = outlier).
    """
    if backend == "python":
        from .pure_python import segment_cuboids as _py

        return _py(points, params, verbose=verbose)
    if backend != "rust":
        raise ValueError(f"backend must be 'rust' or 'python', got {backend!r}")
    _require_rust()
    d = _core.segment_cuboids(
        np.asarray(points, dtype=np.float64),
        _params_json(params),
        history=history,
        threads=_threads_arg(threads),
    )
    patches = [
        Patch(p["indices"], p["normal"], p["centroid"], p["rms"]) for p in d["patches"]
    ]
    result = SegmentationResult(
        cuboids=d["cuboids"],
        labels=d["labels"],
        faces=d["faces"],
        objective=d["objective"],
        sigma=d["sigma"],
        spacing=d["spacing"],
        normals=d["normals"],
        patches=patches,
        patch_labels=d["patch_labels"],
        initial_cuboids=d["initial_cuboids"],
        history=_snapshots(d["history"]),
        log=list(d["log"]),
        timings=dict(d["timings"]),
        backend="rust",
        threads=d["threads"],
    )
    if verbose:
        print("\n".join(result.log))
    return result


def face_costs(
    cuboid, points, normals, sigma: float, normal_weight: float
) -> np.ndarray:
    """(N,6) cost of every point for every face of one cuboid."""
    _require_rust()
    return _core.face_costs(
        cuboid, np.asarray(points, float), normals, sigma, normal_weight
    )


def point_costs(
    cuboid, points, normals, sigma, normal_weight, outlier_cost, *, threads=None
) -> np.ndarray:
    """(N,) cost of each point if this cuboid were the only box."""
    _require_rust()
    return _core.point_costs(
        cuboid,
        np.asarray(points, float),
        normals,
        sigma,
        normal_weight,
        outlier_cost,
        threads=_threads_arg(threads),
    )


def assign_points(
    points,
    cuboids,
    normals=None,
    *,
    sigma: float,
    normal_weight: float = 4.0,
    outlier_cost: float = 12.25,
    min_face_points: int = 10,
    threads: int | None = None,
) -> Assignment:
    """Cheapest (cuboid, face) of every point, or outlier; stores the face support
    on the cuboids (cuboid.face_support)."""
    _require_rust()
    d = _core.assign_points(
        np.asarray(points, float),
        list(cuboids),
        normals,
        sigma=sigma,
        normal_weight=normal_weight,
        outlier_cost=outlier_cost,
        min_face_points=min_face_points,
        threads=_threads_arg(threads),
    )
    return _assignment(d)


def objective(assignment: Assignment, n_boxes: int, penalty_per_box: float) -> float:
    """J = truncated assignment cost + beta * number of boxes."""
    return float(assignment.costs.sum() + penalty_per_box * n_boxes)


def optimize_cuboid(
    cuboid,
    points,
    faces,
    *,
    sigma: float,
    spacing: float,
    normals=None,
    other_points=None,
    params: SegmentationParams | None = None,
    threads: int | None = None,
):
    """Return a copy of `cuboid` fitted to `points` (each on face `faces[i]`)."""
    _require_rust()
    return _core.optimize_cuboid(
        cuboid,
        np.asarray(points, float),
        np.asarray(faces),
        sigma=sigma,
        spacing=spacing,
        normals=normals,
        other_points=other_points,
        params_json=_params_json(params),
        threads=_threads_arg(threads),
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
    history: bool = True,
    threads: int | None = None,
) -> LloydResult:
    """Alternate assignment and refit from the given cuboids (see lloyd.rs)."""
    _require_rust()
    d = _core.generalized_lloyd(
        np.asarray(points, float),
        list(cuboids),
        normals,
        sigma=sigma,
        spacing=spacing,
        params_json=_params_json(params),
        stage=stage,
        history=history,
        threads=_threads_arg(threads),
    )
    return LloydResult(
        d["cuboids"],
        _assignment(d["assignment"]),
        d["objective"],
        d["n_iter"],
        d["converged"],
        _snapshots(d["history"]),
    )


def rust_default_params() -> dict:
    """The Rust library's default parameters (Rust field names)."""
    _require_rust()
    return json.loads(_core.default_params_json())


def __getattr__(name):
    # `cuboid_seg.pure_python` is imported only when used (it needs SciPy)
    if name in ("pure_python", "synthetic", "visualization", "metrics"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'cuboid_seg' has no attribute {name!r}")


__all__ = [
    "segment_cuboids",
    "SegmentationParams",
    "SegmentationResult",
    "Cuboid",
    "assign_points",
    "face_costs",
    "point_costs",
    "objective",
    "optimize_cuboid",
    "generalized_lloyd",
    "set_num_threads",
    "get_num_threads",
    "max_threads",
    "Assignment",
    "LloydResult",
    "Patch",
    "Snapshot",
    "is_rotation",
    "project_to_rotation",
    "EDGES",
    "FACE_AXES",
    "FACE_NAMES",
    "FACE_SIGNS",
    "N_FACES",
    "face_index",
    "RUST_AVAILABLE",
    "rust_default_params",
]
