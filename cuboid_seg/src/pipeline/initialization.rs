//! Initial cuboids: box hypotheses from planar patches, then model selection.
//!
//! 1. Candidates from pairs / triples of patches
//! ---
//! Two patches can be two faces of one box if they are
//!     (i)  close: adjacent, or separated by less than near_fraction x the larger
//!          patch's diameter (their common edge may be hidden by another box),
//!     (ii) perpendicular:  |n_a . n_b| < sin(perpendicular_tol_deg),
//!     (iii) arranged as a CONVEX corner.
//! PCA normals have no sign, so (iii) is used to CHOOSE the signs: each normal is
//! flipped so the other patch lies behind its plane (n_a . (p_b - c_a) < 0). The
//! oriented normals are then the boxes' outward face normals. Three mutually
//! valid patches (a box corner) give a stronger candidate.
//!
//! Orientation of a candidate: R = closest rotation (SVD) to [n_a, n_b, n_c]
//! (n_c = n_a x n_b for a pair).
//!
//! Extents: along each box axis, the points of the patches whose PLANE contains
//! that axis give an interval [percentile qt, percentile 100-qt]; a patch whose
//! NORMAL is along the axis fixes that side at its plane position. Two variants:
//!     "intersection" of the intervals - right when a patch is shared with another
//!                     box (coplanar faces of touching boxes);
//!     "union"       - right when faces are partly hidden by other boxes.
//! Both are generated; the selection decides.
//!
//! 2. Selection (facility location)
//! ---
//! Each candidate k is scored on all points with the assignment cost c_ik
//! (assignment::point_costs). We choose the subset S minimising
//! ```text
//!     J(S) = sum_i min(c_out, min_{k in S} c_ik) + beta |S|
//! ```
//! subject to: boxes of S do not overlap (shared volume <= max_overlap), and no
//! candidate has many dense surface points deeper than 3 sigma + 2 spacing INSIDE
//! it (impossible for opaque boxes). Optimisation: multi-start greedy (each of the
//! n_starts best single candidates forced first, the rest added greedily while the
//! decrease of J exceeds beta), then a local search that removes one chosen box,
//! forbids it and refills, keeping the change if J decreases. All boxes come from
//! hypotheses generated simultaneously; nothing is fitted and removed one by one.

use super::SegmentationParams;
use super::assignment::point_costs;
use super::patches::{Patch, patch_distances};
use crate::cuboid::{Cuboid, project_to_rotation};
use crate::stats::{median, percentile, percentile_of};
use nalgebra::{Matrix3, Point3, SymmetricEigen, Vector3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::FRAC_PI_2;
use std::sync::LazyLock;

#[derive(Debug, Clone)]
pub struct Candidate {
    pub cuboid: Cuboid,
    pub patch_ids: Vec<usize>, // patches it was built from (one, two or three)
}

/// How the extents of a candidate combine the patches' intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExtentMode {
    Intersection,
    Union,
}

// ----------------------------------------------------------------------------------------
// Box hypotheses
// ----------------------------------------------------------------------------------------

/// Signs of two patch normals that make the pair a CONVEX corner: each patch
/// must lie behind the other's plane (median signed distance < 0).
fn orient_pair(points: &[Point3<f64>], pa: &Patch, pb: &Patch) -> (Vector3<f64>, Vector3<f64>) {
    let mut na = pa.normal;
    let mut nb = pb.normal;
    let mut da: Vec<f64> = pb
        .indices
        .iter()
        .map(|&i| (points[i] - pa.centroid).dot(&na))
        .collect();
    if median(&mut da) > 0.0 {
        na = -na;
    }
    let mut db: Vec<f64> = pa
        .indices
        .iter()
        .map(|&i| (points[i] - pb.centroid).dot(&nb))
        .collect();
    if median(&mut db) > 0.0 {
        nb = -nb;
    }
    (na, nb)
}

/// Box hypothesis from 2-3 patches with outward normals (see module docstring).
pub fn cuboid_from_patches(
    points: &[Point3<f64>],
    patches: &[&Patch],
    normals_out: &[Vector3<f64>],
    spacing: f64,
    sigma: f64,
    params: &SegmentationParams,
    mode: ExtentMode,
) -> Option<Cuboid> {
    let p = params;
    let third = if normals_out.len() == 3 {
        normals_out[2]
    } else {
        normals_out[0].cross(&normals_out[1])
    };
    let mut m = Matrix3::from_columns(&[normals_out[0], normals_out[1], third]);
    if m.determinant() < 0.0 {
        let c = -m.column(2);
        m.set_column(2, &c);
    }
    let rotation = project_to_rotation(&m);
    let r = *rotation.matrix();
    let rt = r.transpose();
    // coordinates along the box axes
    let qs: Vec<Vec<Vector3<f64>>> = patches
        .iter()
        .map(|pt| pt.indices.iter().map(|&i| rt * points[i].coords).collect())
        .collect();
    // axis each face is normal to, and on which side
    let mut axis_of = Vec::with_capacity(normals_out.len());
    let mut side_of = Vec::with_capacity(normals_out.len());
    for n in normals_out {
        let local = rt * n;
        let mut ax = 0;
        for k in 1..3 {
            if local[k].abs() > local[ax].abs() {
                ax = k;
            }
        }
        axis_of.push(ax);
        side_of.push(if local[ax] > 0.0 {
            1
        } else if local[ax] < 0.0 {
            -1
        } else {
            0
        });
    }
    let mut keep: Vec<Vec<bool>> = qs.iter().map(|q| vec![true; q.len()]).collect();
    let mut lo = Vector3::repeat(f64::NEG_INFINITY);
    let mut hi = Vector3::repeat(f64::INFINITY);
    let tol = 3.0 * sigma + spacing;
    let qt = p.extent_percentile;
    // Axes contained in more patches first; later axes only use points inside the
    // intervals found so far (cuts a patch shared by two boxes down to this box).
    let contain: Vec<usize> = (0..3)
        .map(|ax| axis_of.iter().filter(|&&a| a != ax).count())
        .collect();
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by_key(|&a| std::cmp::Reverse(contain[a])); // stable, like Python's sorted
    for ax in order {
        for (i, q) in qs.iter().enumerate() {
            if axis_of[i] != ax {
                // patch plane contains this axis
                let mut v: Vec<f64> = q
                    .iter()
                    .zip(&keep[i])
                    .filter(|(_, k)| **k)
                    .map(|(x, _)| x[ax])
                    .collect();
                if v.len() < 10 {
                    return None;
                }
                let vlo = percentile(&mut v, qt);
                let vhi = percentile(&mut v, 100.0 - qt);
                if mode == ExtentMode::Intersection || !lo[ax].is_finite() {
                    lo[ax] = lo[ax].max(vlo);
                    hi[ax] = hi[ax].min(vhi);
                } else {
                    lo[ax] = lo[ax].min(vlo);
                    hi[ax] = hi[ax].max(vhi);
                }
            }
        }
        for (i, q) in qs.iter().enumerate() {
            if axis_of[i] == ax {
                // face normal to this axis: fixes a side
                let mut v: Vec<f64> = q.iter().map(|x| x[ax]).collect();
                let pos = median(&mut v);
                if side_of[i] > 0 {
                    hi[ax] = pos;
                } else {
                    lo[ax] = pos;
                }
            }
        }
        for (i, q) in qs.iter().enumerate() {
            for (k, x) in keep[i].iter_mut().zip(q) {
                *k &= x[ax] >= lo[ax] - tol && x[ax] <= hi[ax] + tol;
            }
        }
    }
    let h = (hi - lo) / 2.0;
    if !h.iter().all(|v| v.is_finite())
        || h.iter().any(|&v| v < p.min_half_extent_spacings * spacing)
    {
        return None;
    }
    let center = r * ((lo + hi) / 2.0);
    Cuboid::new(Point3::from(center), r, h).ok()
}

/// np.allclose(a, b, atol=atol) (rtol = 1e-5).
fn allclose(a: &Vector3<f64>, b: &Vector3<f64>, atol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= atol + 1e-5 * b[k].abs())
}

/// All pair and triple hypotheses (both extent variants). With `require_new`,
/// only groups containing at least one of those patch ids are generated.
pub fn generate_candidates(
    points: &[Point3<f64>],
    patches: &[Patch],
    spacing: f64,
    sigma: f64,
    params: &SegmentationParams,
    require_new: Option<&HashSet<usize>>,
) -> Vec<Candidate> {
    let p = params;
    let n_patches = patches.len();
    if n_patches < 2 {
        return Vec::new();
    }
    let distances = patch_distances(points, patches, 800, p.seed);
    let diameters: Vec<f64> = patches.iter().map(|pt| pt.diameter).collect();
    let sin_tol = p.perpendicular_tol_deg.to_radians().sin();

    // Valid pairs (a < b), in row-major order like np.nonzero(np.triu(...)).
    let mut pair_list: Vec<(usize, usize)> = Vec::new();
    for a in 0..n_patches {
        for b in (a + 1)..n_patches {
            let near = (p.adjacency_spacings * spacing + 3.0 * sigma)
                .max(p.near_fraction * diameters[a].max(diameters[b]));
            let close = distances[(a, b)] <= near;
            let perpendicular = patches[a].normal.dot(&patches[b].normal).abs() < sin_tol;
            if close && perpendicular {
                pair_list.push((a, b));
            }
        }
    }
    let oriented: Vec<(Vector3<f64>, Vector3<f64>)> = pair_list
        .par_iter()
        .map(|&(a, b)| orient_pair(points, &patches[a], &patches[b]))
        .collect();
    let pair_normals: HashMap<(usize, usize), (Vector3<f64>, Vector3<f64>)> = pair_list
        .iter()
        .copied()
        .zip(oriented.iter().copied())
        .collect();

    let wanted = |ids: &[usize]| require_new.is_none_or(|set| ids.iter().any(|i| set.contains(i)));

    // Groups in the Python order: pairs first, then triples in lexicographic order.
    let mut groups: Vec<(Vec<usize>, Vec<Vector3<f64>>)> = Vec::new();
    for (&(a, b), &(na, nb)) in pair_list.iter().zip(&oriented) {
        if wanted(&[a, b]) {
            groups.push((vec![a, b], vec![na, nb]));
        }
    }
    for a in 0..n_patches {
        for b in (a + 1)..n_patches {
            let Some(&(na1, nb1)) = pair_normals.get(&(a, b)) else {
                continue;
            };
            for c in (b + 1)..n_patches {
                let (Some(&(na2, nc1)), Some(&(nb2, nc2))) =
                    (pair_normals.get(&(a, c)), pair_normals.get(&(b, c)))
                else {
                    continue;
                };
                if !wanted(&[a, b, c]) {
                    continue;
                }
                // the three pairs disagree on a sign
                if na1.dot(&na2) < 0.0 || nb1.dot(&nb2) < 0.0 || nc1.dot(&nc2) < 0.0 {
                    continue;
                }
                groups.push((vec![a, b, c], vec![na1, nb1, nc1]));
            }
        }
    }

    groups
        .par_iter()
        .map(|(group, normals_out)| {
            let group_patches: Vec<&Patch> = group.iter().map(|&i| &patches[i]).collect();
            let mut made: Vec<Cuboid> = Vec::new();
            for mode in [ExtentMode::Intersection, ExtentMode::Union] {
                let Some(cub) = cuboid_from_patches(
                    points,
                    &group_patches,
                    normals_out,
                    spacing,
                    sigma,
                    p,
                    mode,
                ) else {
                    continue;
                };
                // same box twice?
                if made.iter().any(|o| {
                    allclose(&cub.half_extensions, &o.half_extensions, spacing)
                        && allclose(&cub.center.coords, &o.center.coords, spacing)
                }) {
                    continue;
                }
                made.push(cub);
            }
            made.into_iter()
                .map(|cuboid| Candidate {
                    cuboid,
                    patch_ids: group.clone(),
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// Convex hull of 2D points (Andrew's monotone chain), counter-clockwise.
fn convex_hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: &[f64; 2], a: &[f64; 2], b: &[f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(&lower[lower.len() - 2], &lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(&upper[upper.len() - 2], &upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Angle of the minimum-area bounding rectangle of 2D points (rotating calipers:
/// one side of that rectangle is collinear with an edge of the convex hull).
fn min_area_rectangle_angle(u: &[[f64; 2]]) -> f64 {
    let hull = convex_hull(u);
    let hull = if hull.len() >= 3 { hull } else { u.to_vec() };
    let mut angles: Vec<f64> = (0..hull.len())
        .map(|i| {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            (b[1] - a[1]).atan2(b[0] - a[0]).rem_euclid(FRAC_PI_2)
        })
        .collect();
    angles.sort_by(f64::total_cmp);
    angles.dedup();
    let mut best: Option<(f64, f64)> = None;
    for ang in angles {
        let (c, s) = (ang.cos(), ang.sin());
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for q in u {
            let v = [q[0] * c + q[1] * s, -q[0] * s + q[1] * c];
            for k in 0..2 {
                min[k] = min[k].min(v[k]);
                max[k] = max[k].max(v[k]);
            }
        }
        let area = (max[0] - min[0]) * (max[1] - min[1]);
        if best.is_none_or(|(ba, _)| area < ba) {
            best = Some((area, ang));
        }
    }
    best.map(|(_, a)| a).unwrap_or(0.0)
}

/// Box hypothesis from ONE planar patch plus unexplained points behind it.
///
/// For boxes whose other faces are too fragmented to form patches. In-plane
/// orientation: minimum-area rectangle of the patch. The normal is flipped so
/// the support points lie behind the face; depth = robust extent of the
/// support points behind the plane and within the patch's footprint.
pub fn candidate_from_single_patch(
    points: &[Point3<f64>],
    patch: &Patch,
    support_idx: &[usize],
    spacing: f64,
    sigma: f64,
    params: &SegmentationParams,
) -> Option<Cuboid> {
    let p = params;
    if support_idx.is_empty() {
        return None;
    }
    let mut n = patch.normal;
    let c = patch.centroid;
    let x: Vec<Vector3<f64>> = patch.indices.iter().map(|&i| points[i] - c).collect();
    let sup: Vec<Vector3<f64>> = support_idx.iter().map(|&i| points[i] - c).collect();

    // First right singular vector of X - c = top eigenvector of (X - c)^T (X - c).
    let mut scatter = Matrix3::zeros();
    for v in &x {
        scatter += v * v.transpose();
    }
    let eigen = SymmetricEigen::new(scatter);
    let mut top = 0;
    for k in 1..3 {
        if eigen.eigenvalues[k] > eigen.eigenvalues[top] {
            top = k;
        }
    }
    let v0: Vector3<f64> = eigen.eigenvectors.column(top).into_owned();
    let e1 = (v0 - v0.dot(&n) * n).normalize();
    let e2 = n.cross(&e1);
    let uv: Vec<[f64; 2]> = x.iter().map(|v| [v.dot(&e1), v.dot(&e2)]).collect();
    let ang = min_area_rectangle_angle(&uv);
    let u = ang.cos() * e1 + ang.sin() * e2;
    let mut v = n.cross(&u);
    let mut depth: Vec<f64> = sup.iter().map(|q| q.dot(&n)).collect();
    if median(&mut depth) > 0.0 {
        // support must be behind the face
        n = -n;
        v = -v;
    }
    let mut r = Matrix3::from_columns(&[u, v, n]);
    let rt = r.transpose();
    let qp: Vec<Vector3<f64>> = x.iter().map(|q| rt * q).collect();
    let qs: Vec<Vector3<f64>> = sup.iter().map(|q| rt * q).collect();
    let tol = 3.0 * sigma + 2.0 * spacing;
    let qt = p.extent_percentile;
    let lo2 = [
        percentile_of(qp.iter().map(|q| q[0]), qt),
        percentile_of(qp.iter().map(|q| q[1]), qt),
    ];
    let hi2 = [
        percentile_of(qp.iter().map(|q| q[0]), 100.0 - qt),
        percentile_of(qp.iter().map(|q| q[1]), 100.0 - qt),
    ];
    let max_span = (hi2[0] - lo2[0]).max(hi2[1] - lo2[1]);
    let near: Vec<&Vector3<f64>> = qs
        .iter()
        .filter(|q| {
            (0..2).all(|k| q[k] >= lo2[k] - tol && q[k] <= hi2[k] + tol)
                && q[2] < -tol
                && q[2] > -2.0 * max_span
        })
        .collect();
    if near.len() < 10 {
        return None;
    }
    let near_pct = |k: usize, pct: f64| percentile_of(near.iter().map(|q| q[k]), pct);
    // deepest support point = back side
    let mut lo = Vector3::new(
        lo2[0].min(near_pct(0, qt)),
        lo2[1].min(near_pct(1, qt)),
        near_pct(2, qt),
    );
    let mut hi = Vector3::new(
        hi2[0].max(near_pct(0, 100.0 - qt)),
        hi2[1].max(near_pct(1, 100.0 - qt)),
        0.0,
    );
    let h = (hi - lo) / 2.0;
    if h.iter().any(|&v| v < p.min_half_extent_spacings * spacing) {
        return None;
    }
    if r.determinant() < 0.0 {
        // make R a proper rotation
        let c0 = -r.column(0);
        r.set_column(0, &c0);
        let (l0, h0) = (lo[0], hi[0]);
        lo[0] = -h0;
        hi[0] = -l0;
    }
    let center = c + r * ((lo + hi) / 2.0);
    Cuboid::new(center, r, h).ok()
}

// ----------------------------------------------------------------------------------------
// Physical consistency tests
// ----------------------------------------------------------------------------------------

/// Number of points deeper than `depth` inside the box. Surface points cannot
/// be inside an opaque box, so many of them means a wrong hypothesis.
pub fn count_inside(cuboid: &Cuboid, points: &[Point3<f64>], depth: f64) -> usize {
    points
        .iter()
        .filter(|p| cuboid.signed_distance_point(p) < -depth)
        .count()
}

/// 6x6x6 grid of linspace(-0.9, 0.9, 6) in each axis.
static GRID: LazyLock<Vec<Vector3<f64>>> = LazyLock::new(|| {
    let g: Vec<f64> = (0..6).map(|i| -0.9 + 1.8 * i as f64 / 5.0).collect();
    let mut out = Vec::with_capacity(216);
    for &x in &g {
        for &y in &g {
            for &z in &g {
                out.push(Vector3::new(x, y, z));
            }
        }
    }
    out
});

/// Approximate fraction of one box's volume inside the other (deeper than
/// `margin`), the larger of the two ways round, from a 6x6x6 grid of samples.
pub fn volume_overlap(a: &Cuboid, b: &Cuboid, margin: f64) -> f64 {
    let fraction_inside = |x: &Cuboid, y: &Cuboid| {
        GRID.iter()
            .filter(|g| {
                let world = x.point_to_world(&g.component_mul(&x.half_extensions));
                y.signed_distance_point(&world) < -margin
            })
            .count() as f64
            / GRID.len() as f64
    };
    fraction_inside(a, b).max(fraction_inside(b, a))
}

// ----------------------------------------------------------------------------------------
// Selection
// ----------------------------------------------------------------------------------------

/// Everything the greedy selection needs, fixed for one call of select_candidates.
struct Selection<'a> {
    costs: &'a [Vec<f64>],   // (C,N) candidate costs
    valid: &'a [bool],       // (C,)
    overlap: &'a [Vec<f64>], // (C,C)
    cur0: &'a [f64],         // (N,) current per-point costs
    penalty: f64,
    max_overlap: f64,
    max_boxes: Option<usize>,
}

/// gain of adding candidate k: sum_i max(cur_i - c_ki, 0)
fn gain(cur: &[f64], costs: &[f64]) -> f64 {
    cur.iter().zip(costs).map(|(c, k)| (c - k).max(0.0)).sum()
}

impl Selection<'_> {
    /// Greedy facility location with a pairwise no-overlap constraint.
    /// Adds the candidate with the largest gain while the gain exceeds `penalty`.
    /// `first` forces the first pick (multi-start).
    /// Returns (chosen indices, per-point costs, J).
    fn greedy(&self, banned: &HashSet<usize>, first: Option<usize>) -> (Vec<usize>, Vec<f64>, f64) {
        let mut cur = self.cur0.to_vec();
        let mut ok: Vec<bool> = self.valid.to_vec();
        for &b in banned {
            ok[b] = false;
        }
        let mut chosen: Vec<usize> = Vec::new();
        let pick = |k: usize, cur: &mut Vec<f64>, ok: &mut Vec<bool>, chosen: &mut Vec<usize>| {
            chosen.push(k);
            for (c, v) in cur.iter_mut().zip(&self.costs[k]) {
                *c = c.min(*v);
            }
            ok[k] = false;
            for (o, ov) in ok.iter_mut().zip(&self.overlap[k]) {
                *o &= *ov <= self.max_overlap;
            }
        };
        if let Some(f) = first {
            if !ok[f] {
                return (Vec::new(), cur, f64::INFINITY);
            }
            pick(f, &mut cur, &mut ok, &mut chosen);
        }
        while self.max_boxes.is_none_or(|m| chosen.len() < m) {
            let gains: Vec<f64> = (0..self.costs.len())
                .into_par_iter()
                .map(|k| {
                    if ok[k] {
                        gain(&cur, &self.costs[k])
                    } else {
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            // argmax: first maximum
            let mut k = 0;
            for i in 1..gains.len() {
                if gains[i] > gains[k] {
                    k = i;
                }
            }
            if !gains[k].is_finite() || gains[k] <= self.penalty {
                break;
            }
            pick(k, &mut cur, &mut ok, &mut chosen);
        }
        let j = cur.iter().sum::<f64>() + self.penalty * chosen.len() as f64;
        (chosen, cur, j)
    }
}

/// Choose the subset of candidates minimising J (see module docstring).
///
/// current_costs : per-point costs already achieved by `existing` boxes (default: all outliers)
/// existing      : boxes already in the model; overlapping candidates are invalid
/// evidence      : points used for the "inside the box" test (default: all points)
/// Returns (chosen candidates, final per-point costs).
pub fn select_candidates(
    points: &[Point3<f64>],
    normals: Option<&[Vector3<f64>]>,
    candidates: &[Candidate],
    sigma: f64,
    spacing: f64,
    params: &SegmentationParams,
    current_costs: Option<&[f64]>,
    existing: &[Cuboid],
    max_boxes: Option<usize>,
    evidence: Option<&[Point3<f64>]>,
) -> (Vec<Candidate>, Vec<f64>) {
    let p = params;
    let cur0: Vec<f64> = match current_costs {
        Some(c) => c.to_vec(),
        None => vec![p.outlier_cost(); points.len()],
    };
    if candidates.is_empty() {
        return (Vec::new(), cur0);
    }
    let n_candidates = candidates.len();
    let costs: Vec<Vec<f64>> = candidates
        .par_iter()
        .map(|c| {
            point_costs(
                &c.cuboid,
                points,
                normals,
                sigma,
                p.normal_weight,
                p.outlier_cost(),
            )
        })
        .collect();
    let depth = 3.0 * sigma + 2.0 * spacing;
    let ev = evidence.unwrap_or(points);
    let mut valid: Vec<bool> = candidates
        .par_iter()
        .zip(&costs)
        .map(|(c, cost)| {
            let n_inside = count_inside(&c.cuboid, ev, depth) as f64;
            let n_explained = cost.iter().filter(|&&v| v < p.outlier_cost()).count();
            n_inside <= p.max_violation_fraction * n_explained.max(1) as f64
        })
        .collect();
    for cub in existing {
        for i in 0..n_candidates {
            if valid[i] && volume_overlap(&candidates[i].cuboid, cub, depth) > p.max_overlap {
                valid[i] = false;
            }
        }
    }
    let overlap_rows: Vec<Vec<f64>> = (0..n_candidates)
        .into_par_iter()
        .map(|a| {
            (0..n_candidates)
                .map(|b| {
                    if a == b {
                        0.0
                    } else {
                        let (x, y) = if a < b { (a, b) } else { (b, a) };
                        volume_overlap(&candidates[x].cuboid, &candidates[y].cuboid, depth)
                    }
                })
                .collect()
        })
        .collect();
    let selection = Selection {
        costs: &costs,
        valid: &valid,
        overlap: &overlap_rows,
        cur0: &cur0,
        penalty: p.penalty_per_box(),
        max_overlap: p.max_overlap,
        max_boxes,
    };
    let no_ban = HashSet::new();

    // Multi-start greedy.
    let (mut chosen, mut cur, mut j) = selection.greedy(&no_ban, None);
    let single: Vec<f64> = (0..n_candidates)
        .into_par_iter()
        .map(|k| {
            if valid[k] {
                gain(&cur0, &costs[k])
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..n_candidates).collect();
    order.sort_by(|&a, &b| single[b].total_cmp(&single[a])); // argsort(-single), stable
    let starts: Vec<usize> = order
        .into_iter()
        .take(p.n_starts)
        .filter(|&f| valid[f] && single[f] > p.penalty_per_box())
        .collect();
    let results: Vec<(Vec<usize>, Vec<f64>, f64)> = starts
        .par_iter()
        .map(|&f| selection.greedy(&no_ban, Some(f)))
        .collect();
    for (ch2, cur2, j2) in results {
        // same order of comparisons as the sequential Python loop
        if j2 < j - 1e-6 {
            chosen = ch2;
            cur = cur2;
            j = j2;
        }
    }

    // Local search: drop one chosen box for good and refill.
    let mut banned: HashSet<usize> = HashSet::new();
    let mut improved = true;
    while improved {
        improved = false;
        for k in chosen.clone() {
            let mut trial_ban = banned.clone();
            trial_ban.insert(k);
            let (ch2, cur2, j2) = selection.greedy(&trial_ban, None);
            if j2 < j - 1e-6 {
                chosen = ch2;
                cur = cur2;
                j = j2;
                banned.insert(k);
                improved = true;
                break;
            }
        }
    }
    (
        chosen.into_iter().map(|k| candidates[k].clone()).collect(),
        cur,
    )
}

/// Generate candidates from all patches and select an initial set of boxes.
pub fn initialize_cuboids(
    points: &[Point3<f64>],
    normals: Option<&[Vector3<f64>]>,
    patches: &[Patch],
    sigma: f64,
    spacing: f64,
    params: &SegmentationParams,
    evidence: Option<&[Point3<f64>]>,
) -> Vec<Cuboid> {
    let candidates = generate_candidates(points, patches, spacing, sigma, params, None);
    let (chosen, _) = select_candidates(
        points,
        normals,
        &candidates,
        sigma,
        spacing,
        params,
        None,
        &[],
        None,
        evidence,
    );
    chosen.into_iter().map(|c| c.cuboid).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_area_rectangle_of_a_rotated_rectangle() {
        let (c, s) = (0.3f64.cos(), 0.3f64.sin());
        let mut pts = Vec::new();
        for i in 0..=20 {
            for j in 0..=10 {
                let (x, y) = (i as f64 * 0.1, j as f64 * 0.05);
                pts.push([x * c - y * s, x * s + y * c]);
            }
        }
        let ang = min_area_rectangle_angle(&pts);
        assert!(
            (ang - 0.3).abs() < 1e-9 || (ang - 0.3 - FRAC_PI_2).abs() < 1e-9,
            "{ang}"
        );
    }
}
