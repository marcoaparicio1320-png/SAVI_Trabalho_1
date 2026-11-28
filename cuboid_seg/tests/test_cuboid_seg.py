"""The original tests, run on BOTH implementations (fixture `impl`: the Rust library
`cuboid_seg` and the pure-Python sub-library `cuboid_seg.pure_python`).

Run:  python -m pytest -q   (options --threads N and --backend rust|python|both, see conftest.py)
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cuboid_seg import FACE_AXES, FACE_SIGNS, N_FACES, SegmentationParams
from cuboid_seg.metrics import label_accuracy as accuracy
from cuboid_seg.synthetic import (
    place_on_face,
    sample_cuboid_surface,
    touching_boxes_cloud,
)

# Dense multi-view clouds need a larger box penalty than the default (see README).
MULTIVIEW = SegmentationParams(box_penalty=12.25 * 1000)


@pytest.fixture
def box(impl):
    return impl.Cuboid.from_rotvec(
        [0.3, -0.2, 0.5], [0.4, -0.7, 1.1], [0.4, 0.25, 0.15]
    )


@pytest.fixture(scope="module")
def three_boxes():
    import cuboid_seg

    A = cuboid_seg.Cuboid.from_rotvec([0, 0, 0.15], [0, 0, 0.4], [0.20, 0.15, 0.15])
    B = place_on_face(A, 0, [0.12, 0.10, 0.10], offset=(0.0, -0.05))
    C = place_on_face(A, 4, [0.10, 0.08, 0.06], spin_deg=25, offset=(-0.05, 0.02))
    return [A, B, C]


# ------------------------------------------------------------------ Cuboid
def test_rejects_invalid_boxes(impl):
    with pytest.raises(ValueError):
        impl.Cuboid([0, 0, 0], np.diag([1, 1, -1]), [1, 1, 1])  # reflection
    with pytest.raises(ValueError):
        impl.Cuboid([0, 0, 0], np.eye(3), [1, 0, 1])  # zero extent


def test_finite_face_distance_matches_box_sdf(box):
    """min over the 6 finite faces = |signed distance to the solid box|."""
    P = box.center + np.random.default_rng(0).normal(scale=0.6, size=(5000, 3))
    d = np.sqrt(box.face_sq_distances(P).min(1))
    assert np.allclose(d, np.abs(box.signed_distance(P)), atol=1e-12)


def test_finite_face_distance_matches_brute_force(box):
    n = 201
    u = np.linspace(-1, 1, n)
    UU, VV = np.meshgrid(u, u)
    P = box.center + np.random.default_rng(1).normal(scale=0.5, size=(100, 3))
    d = np.sqrt(box.face_sq_distances(P))
    h = box.half_extents
    for f in range(N_FACES):
        j = FACE_AXES[f]
        a, b = [l for l in range(3) if l != j]
        G = np.zeros((n * n, 3))
        G[:, j] = FACE_SIGNS[f] * h[j]
        G[:, a] = UU.ravel() * h[a]
        G[:, b] = VV.ravel() * h[b]
        brute = np.sqrt(((P[:, None] - box.to_world(G)[None]) ** 2).sum(-1)).min(1)
        assert np.all(brute >= d[:, f] - 1e-12)
        assert np.all(brute - d[:, f] <= 2 * max(h[a], h[b]) / (n - 1))


# ------------------------------------------------------------------ assignment and refit
def test_assignment_of_touching_boxes(impl, three_boxes):
    P, L = touching_boxes_cloud(three_boxes, np.random.default_rng(0))
    asg = impl.assign_points(P, three_boxes, None, sigma=0.002)
    box = L >= 0
    assert np.mean(asg.labels[box] == L[box]) > 0.99
    assert all(c.face_support.sum() > 0 for c in three_boxes)


def test_optimizer_recovers_a_box(impl, box):
    rng = np.random.default_rng(1)
    P, F = sample_cuboid_surface(box, 5000, rng, faces=[0, 2, 4], noise_sigma=0.003)
    start = impl.Cuboid(
        box.center + [0.03, -0.02, 0.02],
        box.rotation @ Rotation.from_rotvec([0.08, -0.05, 0.06]).as_matrix(),
        box.half_extents * [1.2, 0.85, 1.1],
    )
    est = impl.optimize_cuboid(start, P, F, sigma=0.003, spacing=0.01)
    assert np.abs(est.center - box.center).max() < 0.003
    assert np.abs(est.half_extents - box.half_extents).max() < 0.003


# ------------------------------------------------------------------ full pipeline
def test_single_box(impl):
    A = impl.Cuboid.from_rotvec([0, 0, 0.15], [0.1, -0.2, 0.7], [0.25, 0.18, 0.15])
    P, L = touching_boxes_cloud([A], np.random.default_rng(2), floor_z=None)
    r = impl.segment_cuboids(P)
    assert r.n_boxes == 1
    assert (
        np.abs(np.sort(r.cuboids[0].dimensions) - np.sort(A.dimensions)).max() < 0.005
    )


def test_three_touching_boxes(impl, three_boxes):
    P, L = touching_boxes_cloud(three_boxes, np.random.default_rng(0))
    r = impl.segment_cuboids(P, MULTIVIEW)
    assert r.n_boxes == 3
    assert accuracy(L, r.labels) > 0.98
    assert len(r.labels) == len(P) and len(r.history) > 0
    assert set(r.timings) == {
        "preprocessing",
        "patches",
        "initialization",
        "lloyd",
        "number_of_boxes",
    }


def test_units_do_not_matter(impl, three_boxes):
    P, _ = touching_boxes_cloud(three_boxes[:2], np.random.default_rng(3))
    r_m = impl.segment_cuboids(P, MULTIVIEW)
    r_mm = impl.segment_cuboids(P * 1000, SegmentationParams(box_penalty=12.25 * 1000))
    assert r_m.n_boxes == r_mm.n_boxes == 2
    assert np.mean(r_m.labels == r_mm.labels) > 0.99
