//! Re-fit one cuboid to the points assigned to it (9 degrees of freedom).
//!
//! Parameters x (9 numbers)
//! ---
//! ```text
//!     x = [ t (3) | w (3) | u (3) ]
//!
//!     t : centre
//!     w : rotation INCREMENT as a rotation vector, applied to the current rotation R0
//!             R(w) = R0 @ exp([w]_x)            (exp = Rodrigues' formula)
//!         so R is always a proper rotation (never an arbitrary 3x3 matrix), and the
//!         optimisation starts at w = 0, far from the singularities of any angle set.
//!     u : log of the half-extents above a minimum
//!             h = h_min + exp(u)                (h > h_min > 0 for any u)
//! ```
//! Residuals (all divided by sigma, so they are in units of the noise)
//! ---
//! For each point on face (j, s), with local coordinates q = R^T (p - t) and the
//! two in-face axes a, b:
//! ```text
//!     plane    q_j - s h_j                         distance to the face's plane
//!     bounds   max(0, |q_a| - h_a),  max(0, |q_b| - h_b)
//!                                                  how far it lies beyond the face's edges
//!     normal   w_n * (R^T n)_a,  w_n * (R^T n)_b   the normal should be +-e_j, so its
//!                                                  in-face components should vanish
//! ```
//! (the sum of the first three squared is exactly the finite-face distance d^2).
//!
//! For each SIDE of the box with no observed face (e.g. the back of a box seen
//! from the front), "tightness" pulls the side to the extent of the points on the
//! perpendicular faces. Along axis l those points are ~uniform on [-h_l, h_l], so
//! their (100 - qt)% percentile sits at h_l (1 - 2 qt/100):
//! ```text
//!     tightness   w_t sqrt(n) * ( h_l (1 - 2 qt/100) - percentile_(100-qt)(+-q_l) )
//! ```
//! Without it nothing would stop an unobserved side from drifting away.
//!
//! For points of OTHER boxes near this one (boxes cannot interpenetrate), with sd
//! their signed distance to this box:
//! ```text
//!     interior   w_in * max(0, -sd - 2 sigma)
//! ```
//! Point residuals go through a robust loss rho (soft-L1 by default) so that
//! mis-assigned points have bounded influence; the tightness terms stay quadratic.
//! The trust-region least-squares solver of `least_squares.rs` (a port of SciPy's
//! "trf" method) minimises the sum of squares.

use super::SegmentationParams;
use super::least_squares::{LeastSquaresOptions, least_squares_trf};
use crate::cuboid::{Cuboid, FACES, rotation_from_rotvec};
use crate::stats::{even_subsample, percentile};
use nalgebra::{DVector, Matrix3, Point3, Vector3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RobustLoss {
    Linear,
    Huber,
    SoftL1,
    Cauchy,
}

impl RobustLoss {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "linear" => Ok(Self::Linear),
            "huber" => Ok(Self::Huber),
            "soft_l1" => Ok(Self::SoftL1),
            "cauchy" => Ok(Self::Cauchy),
            other => Err(format!("unknown loss {other:?}")),
        }
    }
}

/// Signed residual r' with r'^2 = c^2 rho((r/c)^2), so that least squares
/// minimises a robust loss for these residuals and a plain one for others.
/// ```text
///     soft_l1: rho(z) = 2 (sqrt(1 + z) - 1)     huber: z if z <= 1 else 2 sqrt(z) - 1
///     cauchy:  rho(z) = log(1 + z)              linear: rho(z) = z
/// ```
#[inline]
pub fn robust(r: f64, loss: RobustLoss, c: f64) -> f64 {
    if loss == RobustLoss::Linear {
        return r;
    }
    let z = (r / c).powi(2);
    let rho = match loss {
        RobustLoss::SoftL1 => 2.0 * ((1.0 + z).sqrt() - 1.0),
        RobustLoss::Huber => {
            if z <= 1.0 {
                z
            } else {
                2.0 * z.sqrt() - 1.0
            }
        }
        RobustLoss::Cauchy => z.ln_1p(),
        RobustLoss::Linear => unreachable!(),
    };
    let sign = if r > 0.0 {
        1.0
    } else if r < 0.0 {
        -1.0
    } else {
        0.0
    };
    sign * c * rho.sqrt()
}

/// One "tightness" term: axis l, side sign, indices of the points on perpendicular faces.
struct TightTerm {
    axis: usize,
    sign: f64,
    members: Vec<usize>,
}

/// Return a copy of `cuboid` fitted to `points` (each assigned to a face in `faces`).
/// `other_points`: points of the other boxes (for the no-interpenetration term).
pub fn optimize_cuboid(
    cuboid: &Cuboid,
    points: &[Point3<f64>],
    faces: &[usize],
    sigma: f64,
    spacing: f64,
    normals: Option<&[Vector3<f64>]>,
    other_points: Option<&[Point3<f64>]>,
    params: &SegmentationParams,
) -> Cuboid {
    let p = params;
    let mut n = points.len();
    if n < 10 {
        return cuboid.clone();
    }
    // Deterministic subsample: the same points give the same fit, so Lloyd can settle.
    let (points, faces, normals): (Vec<Point3<f64>>, Vec<usize>, Option<Vec<Vector3<f64>>>) =
        if n > p.max_points_opt {
            let sel = even_subsample(n, p.max_points_opt);
            n = p.max_points_opt;
            (
                sel.iter().map(|&i| points[i]).collect(),
                sel.iter().map(|&i| faces[i]).collect(),
                normals.map(|nn| sel.iter().map(|&i| nn[i]).collect()),
            )
        } else {
            (
                points.to_vec(),
                faces.to_vec(),
                normals.map(|nn| nn.to_vec()),
            )
        };
    let loss = RobustLoss::parse(&p.robust_loss).unwrap_or(RobustLoss::SoftL1);

    // Face axis j, sign s and in-face axes a, b of every point.
    let j: Vec<usize> = faces.iter().map(|&f| FACES[f].axis).collect();
    let s: Vec<f64> = faces.iter().map(|&f| FACES[f].sign).collect();
    let a: Vec<usize> = j.iter().map(|&jj| (jj + 1) % 3).collect();
    let b: Vec<usize> = j.iter().map(|&jj| (jj + 2) % 3).collect();

    let r0: Matrix3<f64> = *cuboid.rotation.matrix();
    let h_min = p.min_half_extent_spacings * spacing;
    let h0 = cuboid.half_extensions.map(|v| v.max(1.05 * h_min));
    let mut x0 = DVector::zeros(9);
    for k in 0..3 {
        x0[k] = cuboid.center[k];
        x0[6 + k] = (h0[k] - h_min).ln();
    }

    // Tightness terms: one per (axis l, side) that has no observed face.
    let qt = p.extent_percentile;
    let shrink = 1.0 - 2.0 * qt / 100.0;
    let w_t = p.tightness_weight * (n as f64).sqrt();
    let mut side_counts = [[0usize; 2]; 3];
    for i in 0..n {
        side_counts[j[i]][if s[i] < 0.0 { 1 } else { 0 }] += 1;
    }
    let mut tight_terms: Vec<TightTerm> = Vec::new();
    for l in 0..3 {
        let across: Vec<usize> = (0..n).filter(|&i| j[i] != l).collect();
        if across.len() < 10 {
            continue;
        }
        for (k, sign) in [(0usize, 1.0f64), (1, -1.0)] {
            if side_counts[l][k] < 10 {
                tight_terms.push(TightTerm {
                    axis: l,
                    sign,
                    members: across.clone(),
                });
            }
        }
    }

    // Points of other boxes that could end up inside this one (selected once).
    let mut other: Vec<Point3<f64>> = Vec::new();
    if let Some(op) = other_points {
        if !op.is_empty() && p.interior_weight > 0.0 {
            let limit = h0.add_scalar(0.25 * h0.max() + 3.0 * sigma);
            other = op
                .iter()
                .filter(|q| {
                    let local = cuboid.point_to_local(q).abs();
                    (0..3).all(|k| local[k] <= limit[k])
                })
                .copied()
                .collect();
            if other.len() > p.max_points_opt {
                other = even_subsample(other.len(), p.max_points_opt)
                    .into_iter()
                    .map(|i| other[i])
                    .collect();
            }
        }
    }
    let margin = 2.0 * sigma;
    let use_normals = normals.is_some() && p.normal_residual_weight > 0.0;
    let n_point_residuals = n * if use_normals { 5 } else { 3 };
    let n_residuals = n_point_residuals + tight_terms.len() + other.len();

    let unpack = |x: &DVector<f64>| -> (Vector3<f64>, Matrix3<f64>, Vector3<f64>) {
        let t = Vector3::new(x[0], x[1], x[2]);
        let r = r0 * rotation_from_rotvec(&Vector3::new(x[3], x[4], x[5]));
        let h = Vector3::new(x[6].exp(), x[7].exp(), x[8].exp()).add_scalar(h_min);
        (t, r, h)
    };

    let residuals = |x: &DVector<f64>| -> DVector<f64> {
        let (t, r, h) = unpack(x);
        let rt = r.transpose();
        let q: Vec<Vector3<f64>> = points.iter().map(|pt| rt * (pt.coords - t)).collect();
        let mut out: Vec<f64> = Vec::with_capacity(n_residuals);
        // plane
        out.extend((0..n).map(|i| (q[i][j[i]] - s[i] * h[j[i]]) / sigma));
        // bounds
        out.extend((0..n).map(|i| (q[i][a[i]].abs() - h[a[i]]).max(0.0) / sigma));
        out.extend((0..n).map(|i| (q[i][b[i]].abs() - h[b[i]]).max(0.0) / sigma));
        // normals in local coordinates
        if use_normals {
            let nn = normals.as_ref().unwrap();
            let nl: Vec<Vector3<f64>> = nn.iter().map(|v| rt * v).collect();
            let w_n = p.normal_residual_weight;
            out.extend((0..n).map(|i| w_n * nl[i][a[i]]));
            out.extend((0..n).map(|i| w_n * nl[i][b[i]]));
        }
        for v in out.iter_mut() {
            *v = robust(*v, loss, p.robust_scale);
        }

        for term in &tight_terms {
            let mut values: Vec<f64> = term
                .members
                .iter()
                .map(|&m| term.sign * q[m][term.axis])
                .collect();
            let pct = percentile(&mut values, 100.0 - qt);
            out.push(w_t * (h[term.axis] * shrink - pct) / sigma);
        }

        for o in &other {
            let d = (rt * (o.coords - t)).abs() - h;
            let sd = d.sup(&Vector3::zeros()).norm() + d.max().min(0.0);
            let r_in = p.interior_weight * (-sd - margin).max(0.0) / sigma;
            out.push(robust(r_in, loss, p.robust_scale));
        }
        DVector::from_vec(out)
    };

    let solution = least_squares_trf(
        residuals,
        x0,
        LeastSquaresOptions {
            max_nfev: p.max_nfev,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
        },
    );
    let (t, r, h) = unpack(&solution.x);
    match Cuboid::new(Point3::from(t), r, h) {
        Ok(mut fitted) => {
            fitted.label = cuboid.label;
            fitted.face_support = cuboid.face_support;
            fitted
        }
        Err(_) => cuboid.clone(),
    }
}
