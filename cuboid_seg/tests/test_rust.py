"""Tests of the Rust library itself: agreement with the pure-Python sub-library,
thread control, parameters, Python object protocol and errors.

The session's thread count comes from --threads / CUBOID_SEG_THREADS (conftest.py).
"""

import copy
import dataclasses
import pickle

import numpy as np
import pytest

import cuboid_seg
from cuboid_seg import SegmentationParams, pure_python
from cuboid_seg.metrics import compare_boxes, label_accuracy, label_agreement
from cuboid_seg.synthetic import place_on_face, touching_boxes_cloud

pytestmark = pytest.mark.rust
MULTIVIEW = SegmentationParams(box_penalty=12.25 * 1000)


@pytest.fixture(scope="module")
def scene():
    A = cuboid_seg.Cuboid.from_rotvec([0, 0, 0.15], [0, 0, 0.4], [0.20, 0.15, 0.15])
    B = place_on_face(A, 0, [0.12, 0.10, 0.10], offset=(0.0, -0.05))
    C = place_on_face(A, 4, [0.10, 0.08, 0.06], spin_deg=25, offset=(-0.05, 0.02))
    P, L = touching_boxes_cloud([A, B, C], np.random.default_rng(0))
    return [A, B, C], P, L


@pytest.fixture(scope="module")
def rust_result(scene):
    return cuboid_seg.segment_cuboids(scene[1], MULTIVIEW)


@pytest.fixture(scope="module")
def python_result(scene):
    return pure_python.segment_cuboids(scene[1], MULTIVIEW)


# ------------------------------------------------------------------ Rust == pure Python
def test_rust_matches_python(rust_result, python_result):
    rs, py = rust_result, python_result
    assert rs.backend == "rust" and py.backend == "python"
    assert py.n_boxes == rs.n_boxes == 3
    assert abs(py.objective - rs.objective) <= 1e-3 * abs(py.objective)
    assert label_agreement(py.labels, rs.labels) > 0.99
    assert abs(py.sigma - rs.sigma) <= 0.05 * py.sigma
    assert abs(py.spacing - rs.spacing) <= 0.05 * py.spacing
    cmp = compare_boxes(py.cuboids, rs.cuboids)
    assert cmp["max_center_error"] < 1e-3 and cmp["max_size_error"] < 2e-3


def test_backend_argument(scene):
    r = cuboid_seg.segment_cuboids(scene[1][:6000], backend="python")
    assert r.backend == "python" and isinstance(r.cuboids[0], pure_python.Cuboid)
    with pytest.raises(ValueError):
        cuboid_seg.segment_cuboids(scene[1], backend="fortran")


def test_same_costs_as_python(scene):
    boxes, P, _ = scene
    for b in boxes:
        pb = pure_python.Cuboid(b.center, b.rotation, b.half_extents)
        assert np.allclose(
            cuboid_seg.point_costs(b, P, None, 0.002, 4.0, 12.25),
            pure_python.point_costs(pb, P, None, 0.002, 4.0, 12.25),
            atol=1e-9,
        )
    a_rs = cuboid_seg.assign_points(P, boxes, sigma=0.002)
    a_py = pure_python.assign_points(P, [b.copy() for b in boxes], sigma=0.002)
    # identical except for exact ties between two faces (decided by the last bit)
    assert np.mean(a_rs.labels != a_py.labels) <= 1e-4
    assert np.mean(a_rs.faces != a_py.faces) <= 1e-4
    assert np.allclose(a_rs.costs, a_py.costs, atol=1e-9)
    assert np.abs(a_rs.face_support - a_py.face_support).max() <= 2


def test_lloyd_from_true_boxes(scene):
    boxes, P, L = scene
    res = cuboid_seg.generalized_lloyd(
        P, boxes, sigma=0.002, spacing=0.0033, params=MULTIVIEW
    )
    assert len(res.cuboids) == 3 and label_accuracy(L, res.assignment.labels) > 0.98
    assert res.history and res.history[0].stage == "lloyd"


# ------------------------------------------------------------------ threads
def test_session_threads_are_used(rust_result, threads):
    assert rust_result.threads == threads == cuboid_seg.get_num_threads()


def test_threads_do_not_change_the_result(scene, rust_result, threads):
    for n in sorted({1, 2, threads}):
        r = cuboid_seg.segment_cuboids(scene[1], MULTIVIEW, threads=n, history=False)
        assert r.threads == n
        assert np.array_equal(r.labels, rust_result.labels)
        assert r.objective == pytest.approx(rust_result.objective, rel=1e-12)
        assert r.history == []


def test_set_num_threads_roundtrip(threads):
    try:
        cuboid_seg.set_num_threads(1)
        assert cuboid_seg.get_num_threads() == 1
        cuboid_seg.set_num_threads(0)
        assert cuboid_seg.get_num_threads() == cuboid_seg.max_threads()
    finally:
        cuboid_seg.set_num_threads(threads)


# ------------------------------------------------------------------ parameters
def test_default_params_match_python():
    rust = cuboid_seg.rust_default_params()
    py = dataclasses.asdict(SegmentationParams())
    py["knn_k"] = py.pop("knn_normals")
    for key, value in py.items():
        assert key in rust, key
        assert rust[key] == value, (key, rust[key], value)


def test_given_scales_are_used(scene):
    p = SegmentationParams(box_penalty=12.25 * 1000, spacing=0.004, sigma=0.002)
    r = cuboid_seg.segment_cuboids(scene[1], p, history=False)
    assert r.spacing == pytest.approx(0.004) and r.sigma == pytest.approx(0.002)


# ------------------------------------------------------------------ Python object protocol
def test_cuboid_object_protocol():
    b = cuboid_seg.Cuboid.from_rotvec(
        [1, 2, 3], [0.1, 0.2, 0.3], [0.5, 0.4, 0.3], label=2
    )
    for c in (pickle.loads(pickle.dumps(b)), copy.deepcopy(b), b.copy()):
        assert np.allclose(c.rotation, b.rotation) and c.label == 2
    b.label = 5
    b.center = [0, 0, 0]
    assert b.label == 5 and np.allclose(b.center, 0)
    with pytest.raises(ValueError):
        b.half_extents = [1, -1, 1]
    q = b.to_local(b.to_world([[0.1, 0.2, 0.3]]))
    assert np.allclose(q, [[0.1, 0.2, 0.3]])
    pb = pure_python.Cuboid(b.center, b.rotation, b.half_extents)
    for name in ("corners", "face_normals", "face_centers", "face_areas", "edges"):
        assert np.allclose(getattr(b, name)(), getattr(pb, name)()), name
    assert np.allclose(b.dimensions, pb.dimensions) and np.allclose(b.rotvec, pb.rotvec)


def test_result_is_consistent(scene, rust_result):
    P = scene[1]
    r = rust_result
    assert r.labels.shape == r.faces.shape == r.patch_labels.shape == (len(P),)
    assert np.all((r.labels >= 0) == (r.faces >= 0))
    assert r.normals.shape == (len(P), 3)
    for k, c in enumerate(r.cuboids):
        assert isinstance(c, cuboid_seg.Cuboid) and c.label == k
        assert cuboid_seg.is_rotation(c.rotation)
    assert r.total_seconds > 0


def test_errors():
    with pytest.raises(ValueError):
        cuboid_seg.segment_cuboids(np.zeros((10, 2)))
    with pytest.raises(ValueError):
        cuboid_seg.segment_cuboids(np.zeros((5, 3)))  # fewer points than neighbours
    with pytest.raises(ValueError):
        cuboid_seg.segment_cuboids(
            np.zeros((100, 3)), SegmentationParams(robust_loss="nope")
        )
