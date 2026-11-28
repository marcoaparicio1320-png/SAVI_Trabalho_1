"""Initial cuboids: box hypotheses from planar patches, then model selection.

1. Candidates from pairs / triples of patches
---------------------------------------------
Two patches can be two faces of one box if they are
    (i)  close: adjacent, or separated by less than near_fraction x the larger
         patch's diameter (their common edge may be hidden by another box),
    (ii) perpendicular:  |n_a . n_b| < sin(perpendicular_tol_deg),
    (iii) arranged as a CONVEX corner.
PCA normals have no sign, so (iii) is used to CHOOSE the signs: each normal is
flipped so the other patch lies behind its plane (n_a . (p_b - c_a) < 0). The
oriented normals are then the boxes' outward face normals. Three mutually
valid patches (a box corner) give a stronger candidate.

Orientation of a candidate: R = closest rotation (SVD) to [n_a, n_b, n_c]
(n_c = n_a x n_b for a pair).

Extents: along each box axis, the points of the patches whose PLANE contains
that axis give an interval [percentile qt, percentile 100-qt]; a patch whose
NORMAL is along the axis fixes that side at its plane position. Two variants:
    "intersection" of the intervals - right when a patch is shared with another
                    box (coplanar faces of touching boxes);
    "union"       - right when faces are partly hidden by other boxes.
Both are generated; the selection decides.

2. Selection (facility location)
--------------------------------
Each candidate k is scored on all points with the assignment cost c_ik
(assignment.point_costs). We choose the subset S minimising

    J(S) = sum_i min(c_out, min_{k in S} c_ik) + beta |S|

subject to: boxes of S do not overlap (shared volume <= max_overlap), and no
candidate has many dense surface points deeper than 3 sigma + 2 spacing INSIDE
it (impossible for opaque boxes). Optimisation: multi-start greedy (each of the
n_starts best single candidates forced first, the rest added greedily while the
decrease of J exceeds beta), then a local search that removes one chosen box,
forbids it and refills, keeping the change if J decreases. All boxes come from
hypotheses generated simultaneously; nothing is fitted and removed one by one.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from .assignment import point_costs
from .cuboid import Cuboid, project_to_rotation
from ..params import SegmentationParams
from ..results import Patch
from .patches import patch_diameter, patch_distances


@dataclass
class Candidate:
    cuboid: Cuboid
    patch_ids: tuple  # patches it was built from (one, two or three)


# ----------------------------------------------------------------------------------------
# Box hypotheses
# ----------------------------------------------------------------------------------------
def _orient_pair(points, pa: Patch, pb: Patch):
    """Signs of two patch normals that make the pair a CONVEX corner: each patch
    must lie behind the other's plane (median signed distance < 0)."""
    na, nb = pa.normal.copy(), pb.normal.copy()
    if np.median((points[pb.indices] - pa.centroid) @ na) > 0:
        na = -na
    if np.median((points[pa.indices] - pb.centroid) @ nb) > 0:
        nb = -nb
    return na, nb


def cuboid_from_patches(
    points, patches, normals_out, *, spacing, sigma, params, mode: str = "intersection"
) -> Cuboid | None:
    """Box hypothesis from 2-3 patches with outward normals (see module docstring)."""
    p = params
    M = np.column_stack(
        normals_out
        if len(normals_out) == 3
        else list(normals_out) + [np.cross(*normals_out)]
    )
    if np.linalg.det(M) < 0:
        M[:, 2] *= -1
    R = project_to_rotation(M)
    Qs = [points[pt.indices] @ R for pt in patches]  # coordinates along the box axes
    axis_of = [
        int(np.argmax(np.abs(R.T @ n))) for n in normals_out
    ]  # axis each face is normal to
    side_of = [int(np.sign((R.T @ n)[a])) for n, a in zip(normals_out, axis_of)]
    keep = [np.ones(len(q), bool) for q in Qs]
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    tol = 3 * sigma + spacing
    qt = p.extent_percentile
    # Axes contained in more patches first; later axes only use points inside the
    # intervals found so far (cuts a patch shared by two boxes down to this box).
    contain = [sum(a != ax for a in axis_of) for ax in range(3)]
    for ax in sorted(range(3), key=lambda a: -contain[a]):
        for i, q in enumerate(Qs):
            if axis_of[i] != ax:  # patch plane contains this axis
                v = q[keep[i], ax]
                if v.size < 10:
                    return None
                vlo, vhi = np.percentile(v, qt), np.percentile(v, 100 - qt)
                if mode == "intersection" or not np.isfinite(lo[ax]):
                    lo[ax], hi[ax] = max(lo[ax], vlo), min(hi[ax], vhi)
                else:
                    lo[ax], hi[ax] = min(lo[ax], vlo), max(hi[ax], vhi)
        for i, q in enumerate(Qs):
            if axis_of[i] == ax:  # face normal to this axis: fixes a side
                pos = np.median(q[:, ax])
                if side_of[i] > 0:
                    hi[ax] = pos
                else:
                    lo[ax] = pos
        for i, q in enumerate(Qs):
            keep[i] &= (q[:, ax] >= lo[ax] - tol) & (q[:, ax] <= hi[ax] + tol)
    h = (hi - lo) / 2
    if not np.all(np.isfinite(h)) or np.any(h < p.min_half_extent_spacings * spacing):
        return None
    return Cuboid(R @ ((lo + hi) / 2), R, h)


def generate_candidates(
    points, patches, *, spacing, sigma, params=None, require_new: set | None = None
) -> list[Candidate]:
    """All pair and triple hypotheses (both extent variants). With `require_new`,
    only groups containing at least one of those patch ids are generated."""
    p = params or SegmentationParams()
    P = len(patches)
    if P < 2:
        return []
    D = patch_distances(points, patches, seed=p.seed)
    diam = np.array([patch_diameter(points, pt) for pt in patches])
    near = np.maximum(
        p.adjacency_spacings * spacing + 3 * sigma,
        p.near_fraction * np.maximum.outer(diam, diam),
    )
    close = D <= near
    np.fill_diagonal(close, False)
    normals = np.array([pt.normal for pt in patches])
    perp = np.abs(normals @ normals.T) < np.sin(np.deg2rad(p.perpendicular_tol_deg))
    pair_normals = {
        (a, b): _orient_pair(points, patches[a], patches[b])
        for a, b in zip(*np.nonzero(np.triu(close & perp)))
    }

    def wanted(ids):
        return require_new is None or any(i in require_new for i in ids)

    cands = []

    def add(group, normals_out):
        made = []
        for mode in ("intersection", "union"):
            box = cuboid_from_patches(
                points,
                [patches[i] for i in group],
                normals_out,
                spacing=spacing,
                sigma=sigma,
                params=p,
                mode=mode,
            )
            if box is None or any(
                np.allclose(box.half_extents, o.half_extents, atol=spacing)
                and np.allclose(box.center, o.center, atol=spacing)
                for o in made
            ):
                continue  # failed, or same box twice
            made.append(box)
            cands.append(Candidate(box, tuple(int(i) for i in group)))

    for (a, b), (na, nb) in pair_normals.items():
        if wanted((a, b)):
            add((a, b), [na, nb])
    for a, b, c in itertools.combinations(range(P), 3):
        if not all(k in pair_normals for k in ((a, b), (a, c), (b, c))) or not wanted(
            (a, b, c)
        ):
            continue
        na1, nb1 = pair_normals[(a, b)]
        na2, nc1 = pair_normals[(a, c)]
        nb2, nc2 = pair_normals[(b, c)]
        if (
            na1 @ na2 < 0 or nb1 @ nb2 < 0 or nc1 @ nc2 < 0
        ):  # the three pairs disagree on a sign
            continue
        add((a, b, c), [na1, nb1, nc1])
    return cands


def _min_area_rectangle_angle(U: np.ndarray) -> float:
    """Angle of the minimum-area bounding rectangle of 2D points (rotating calipers:
    one side of that rectangle is collinear with an edge of the convex hull)."""
    try:
        H = U[ConvexHull(U).vertices]
    except Exception:
        H = U
    E = np.diff(np.vstack([H, H[:1]]), axis=0)
    best = None
    for ang in np.unique(np.mod(np.arctan2(E[:, 1], E[:, 0]), np.pi / 2)):
        c, s = np.cos(ang), np.sin(ang)
        V = U @ np.array([[c, -s], [s, c]])
        area = np.prod(V.max(0) - V.min(0))
        if best is None or area < best[0]:
            best = (area, ang)
    return best[1]


def candidate_from_single_patch(
    points, patch: Patch, support_idx, *, spacing, sigma, params
) -> Cuboid | None:
    """Box hypothesis from ONE planar patch plus unexplained points behind it.

    For boxes whose other faces are too fragmented to form patches. In-plane
    orientation: minimum-area rectangle of the patch. The normal is flipped so
    the support points lie behind the face; depth = robust extent of the
    support points behind the plane and within the patch's footprint."""
    p = params
    n = patch.normal.copy()
    X = points[patch.indices]
    c = patch.centroid
    S = points[np.asarray(support_idx, int)]
    if len(S) == 0:
        return None
    _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
    e1 = Vt[0] - (Vt[0] @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = _min_area_rectangle_angle(np.column_stack([(X - c) @ e1, (X - c) @ e2]))
    u = np.cos(ang) * e1 + np.sin(ang) * e2
    v = np.cross(n, u)
    if np.median((S - c) @ n) > 0:  # support must be behind the face
        n, v = -n, -v
    R = np.column_stack([u, v, n])
    Qp, Qs = (X - c) @ R, (S - c) @ R
    tol = 3 * sigma + 2 * spacing
    qt = p.extent_percentile
    lo2, hi2 = np.percentile(Qp[:, :2], qt, 0), np.percentile(Qp[:, :2], 100 - qt, 0)
    near = (
        np.all((Qs[:, :2] >= lo2 - tol) & (Qs[:, :2] <= hi2 + tol), axis=1)
        & (Qs[:, 2] < -tol)
        & (Qs[:, 2] > -2 * np.max(hi2 - lo2))
    )
    if near.sum() < 10:
        return None
    lo = np.array(
        [
            min(lo2[0], np.percentile(Qs[near, 0], qt)),
            min(lo2[1], np.percentile(Qs[near, 1], qt)),
            np.percentile(Qs[near, 2], qt),
        ]
    )  # deepest support point = back side
    hi = np.array(
        [
            max(hi2[0], np.percentile(Qs[near, 0], 100 - qt)),
            max(hi2[1], np.percentile(Qs[near, 1], 100 - qt)),
            0.0,
        ]
    )
    h = (hi - lo) / 2
    if np.any(h < p.min_half_extent_spacings * spacing):
        return None
    if np.linalg.det(R) < 0:  # make R a proper rotation
        R = R.copy()
        R[:, 0] *= -1
        lo[0], hi[0] = -hi[0], -lo[0]
    return Cuboid(c + R @ ((lo + hi) / 2), R, h)


# ----------------------------------------------------------------------------------------
# Physical consistency tests
# ----------------------------------------------------------------------------------------
def count_inside(cuboid: Cuboid, points, depth: float) -> int:
    """Number of points deeper than `depth` inside the box. Surface points cannot
    be inside an opaque box, so many of them means a wrong hypothesis."""
    return int(np.sum(cuboid.signed_distance(points) < -depth))


_GRID = np.stack(
    np.meshgrid(*[np.linspace(-0.9, 0.9, 6)] * 3, indexing="ij"), -1
).reshape(-1, 3)


def volume_overlap(a: Cuboid, b: Cuboid, margin: float) -> float:
    """Approximate fraction of one box's volume inside the other (deeper than
    `margin`), the larger of the two ways round, from a 6x6x6 grid of samples."""
    in_b = np.mean(b.signed_distance(a.to_world(_GRID * a.half_extents)) < -margin)
    in_a = np.mean(a.signed_distance(b.to_world(_GRID * b.half_extents)) < -margin)
    return float(max(in_a, in_b))


# ----------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------
def _greedy(
    costs,
    valid,
    overlap,
    cur0,
    penalty,
    max_overlap,
    banned=(),
    max_boxes=None,
    first=None,
):
    """Greedy facility location with a pairwise no-overlap constraint.
    costs (C,N): candidate costs; cur0 (N,): current per-point costs.
    Adds the candidate with the largest gain sum_i max(cur_i - c_ki, 0) while
    the gain exceeds `penalty`. `first` forces the first pick (multi-start).
    Returns (chosen indices, per-point costs, J)."""
    cur = cur0.copy()
    ok = valid.copy()
    ok[list(banned)] = False
    chosen = []
    if first is not None:
        if not ok[first]:
            return [], cur, np.inf
        chosen.append(first)
        cur = np.minimum(cur, costs[first])
        ok[first] = False
        ok &= overlap[first] <= max_overlap
    while max_boxes is None or len(chosen) < max_boxes:
        gains = np.where(ok, np.maximum(cur[None, :] - costs, 0).sum(1), -np.inf)
        k = int(np.argmax(gains))
        if not np.isfinite(gains[k]) or gains[k] <= penalty:
            break
        chosen.append(k)
        cur = np.minimum(cur, costs[k])
        ok[k] = False
        ok &= overlap[k] <= max_overlap
    return chosen, cur, float(cur.sum() + penalty * len(chosen))


def select_candidates(
    points,
    normals,
    candidates,
    *,
    sigma,
    spacing,
    params=None,
    current_costs=None,
    existing=None,
    max_boxes: int | None = None,
    evidence=None,
):
    """Choose the subset of candidates minimising J (see module docstring).

    current_costs : per-point costs already achieved by `existing` boxes (default: all outliers)
    existing      : boxes already in the model; overlapping candidates are invalid
    evidence      : points used for the "inside the box" test (default: all points)
    Returns (chosen candidates, final per-point costs)."""
    p = params or SegmentationParams()
    cur0 = (
        np.full(len(points), p.outlier_cost)
        if current_costs is None
        else current_costs.copy()
    )
    if not candidates:
        return [], cur0
    C = len(candidates)
    costs = np.stack(
        [
            point_costs(
                c.cuboid, points, normals, sigma, p.normal_weight, p.outlier_cost
            )
            for c in candidates
        ]
    )
    depth = 3 * sigma + 2 * spacing
    ev = points if evidence is None else evidence
    n_inside = np.array([count_inside(c.cuboid, ev, depth) for c in candidates])
    n_explained = (costs < p.outlier_cost).sum(1)
    valid = n_inside <= p.max_violation_fraction * np.maximum(n_explained, 1)
    for box in existing or []:
        for i in np.flatnonzero(valid):
            if volume_overlap(candidates[i].cuboid, box, depth) > p.max_overlap:
                valid[i] = False
    overlap = np.zeros((C, C))
    for a in range(C):
        for b in range(a + 1, C):
            overlap[a, b] = overlap[b, a] = volume_overlap(
                candidates[a].cuboid, candidates[b].cuboid, depth
            )
    kw = dict(penalty=p.penalty_per_box, max_overlap=p.max_overlap, max_boxes=max_boxes)

    # Multi-start greedy.
    chosen, cur, J = _greedy(costs, valid, overlap, cur0, **kw)
    single = np.where(valid, np.maximum(cur0[None, :] - costs, 0).sum(1), -np.inf)
    for f in np.argsort(-single)[: p.n_starts]:
        if valid[f] and single[f] > p.penalty_per_box:
            ch2, cur2, J2 = _greedy(costs, valid, overlap, cur0, first=int(f), **kw)
            if J2 < J - 1e-6:
                chosen, cur, J = ch2, cur2, J2

    # Local search: drop one chosen box for good and refill.
    banned: set = set()
    improved = True
    while improved:
        improved = False
        for k in list(chosen):
            ch2, cur2, J2 = _greedy(
                costs, valid, overlap, cur0, banned=banned | {k}, **kw
            )
            if J2 < J - 1e-6:
                chosen, cur, J = ch2, cur2, J2
                banned.add(k)
                improved = True
                break
    return [candidates[k] for k in chosen], cur


def initialize_cuboids(
    points, normals, patches, *, sigma, spacing, params=None, evidence=None
):
    """Generate candidates from all patches and select an initial set of boxes."""
    cands = generate_candidates(
        points, patches, spacing=spacing, sigma=sigma, params=params
    )
    chosen, _ = select_candidates(
        points,
        normals,
        cands,
        sigma=sigma,
        spacing=spacing,
        params=params,
        evidence=evidence,
    )
    return [c.cuboid.copy() for c in chosen]
