"""cuboid_seg.pure_python: the pure-Python (NumPy / SciPy) implementation.

The same algorithm as the Rust library, kept as an optional sub-library: a readable
reference, a way to run without compiling Rust, and the baseline for the tests and
the benchmark. It has the same API as the top-level package:

    from cuboid_seg import pure_python as pp
    result = pp.segment_cuboids(points, SegmentationParams(box_penalty=12.25 * 1000))

or, equivalently,  cuboid_seg.segment_cuboids(points, params, backend="python").

Modules (in pipeline order):
    preprocessing   spacing, noise, PCA normals and curvature
    patches         planar patches (region growing)
    initialization  box candidates from patches + model selection
    assignment      point -> (box, face) costs and assignment
    optimization    9-DOF robust refit of one box (scipy least_squares)
    lloyd           alternate assignment and refit (with annealing)
    pipeline        segment_cuboids(): everything, plus adding/merging/removing boxes
    cuboid          the Cuboid class and finite-face distances
"""

from ..constants import EDGES, FACE_AXES, FACE_NAMES, FACE_SIGNS, N_FACES
from ..params import SegmentationParams
from ..results import Assignment, LloydResult, Patch, SegmentationResult, Snapshot
from .assignment import assign_points, face_costs, objective, point_costs
from .cuboid import Cuboid, is_rotation, project_to_rotation
from .lloyd import generalized_lloyd
from .optimization import optimize_cuboid
from .pipeline import segment_cuboids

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
]
