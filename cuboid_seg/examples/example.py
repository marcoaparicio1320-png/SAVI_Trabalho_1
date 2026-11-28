"""Minimal example: segment a synthetic cluster of three touching boxes.

    python examples/example.py                     # Rust library, all cores
    python examples/example.py --threads 1         # Rust on one thread
    python examples/example.py --backend python    # the pure-Python sub-library

Prints the boxes and saves three PNG figures in the current folder.
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # remove to open figures in a window
import numpy as np

from cuboid_seg import Cuboid, SegmentationParams, segment_cuboids
from cuboid_seg.synthetic import place_on_face, touching_boxes_cloud
from cuboid_seg.visualization import (
    plot_objective,
    plot_pipeline,
    visualize_segmentation,
)

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--backend", choices=["rust", "python"], default="rust")
ap.add_argument(
    "--threads", type=int, default=None, help="Rust threads (default: all cores)"
)
args = ap.parse_args()

# 1. A test cluster: box A on the floor, B against A's +x face, C on top of A.
A = Cuboid.from_rotvec(
    center=[0, 0, 0.15], rotvec=[0, 0, 0.4], half_extents=[0.20, 0.15, 0.15]
)
B = place_on_face(A, face=0, half_extents=[0.12, 0.10, 0.10], offset=(0.0, -0.05))
C = place_on_face(
    A, face=4, half_extents=[0.10, 0.08, 0.06], spin_deg=25, offset=(-0.05, 0.02)
)
points, true_labels = touching_boxes_cloud(
    [A, B, C], np.random.default_rng(0)
)  # (N, 3)

# 2. Segment. Dense multi-view clouds need a larger penalty per box than the
#    default: a new box must explain ~1000 points, not ~150 (see README).
params = SegmentationParams(box_penalty=12.25 * 1000)
result = segment_cuboids(
    points, params, verbose=True, backend=args.backend, threads=args.threads
)
where = (
    f"rust, {result.threads} thread(s)" if result.backend == "rust" else "pure python"
)
print(
    f"[{where}] {result.total_seconds:.3f} s:",
    {k: round(v, 3) for k, v in result.timings.items()},
)

# 3. Use the result.
for k, box in enumerate(result.cuboids):
    print(
        f"box {k}: centre {np.round(box.center, 3)}, size {np.round(box.dimensions, 3)}, "
        f"{len(result.points_of(k))} points"
    )
# box.center (3,), box.rotation (3,3) with the box axes as columns, box.half_extents (3,)
# result.labels[i] = box of point i (-1 = outlier); result.faces[i] = its face (0..5)

# 4. Look at it.
plot_pipeline(points, result, path="example_pipeline.png", gt_labels=true_labels)
visualize_segmentation(points, result, path="example_result.png", show_normals=True)
plot_objective(result, path="example_objective.png")
# Interactive (needs a display):
#   visualize_segmentation(points, result, backend="open3d")
#   from cuboid_seg.visualization import browse_iterations; browse_iterations(points, result)
