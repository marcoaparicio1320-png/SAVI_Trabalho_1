//! Assign every point to a (cuboid, face) pair, or to 'outlier'.
//!
//! Cost of explaining point p_i (normal n_i) by face f of cuboid k:
//! ```text
//!     E_ikf = d^2(p_i, face f) / sigma^2  +  lambda_n (1 - |n_i . n_f|)
//!
//!     d^2   : squared distance to the FINITE face (Cuboid::face_squared_distances)
//!     n_f   : the face's outward normal; the absolute value makes the term
//!             independent of the (arbitrary) sign of the PCA normal n_i.
//! ```
//! Each point takes the cheapest (k, f). If even that costs more than the outlier
//! cost c_out = outlier_sigmas^2, the point is an outlier and pays c_out. The
//! objective of a set of K boxes is therefore a truncated (robust) sum plus a
//! model-complexity penalty beta per box:
//! ```text
//!     J = sum_i min(min_{k,f} E_ikf, c_out) + beta K
//! ```

use crate::cuboid::{Cuboid, N_FACES};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

/// Points per parallel work unit (fixed, so results never depend on scheduling).
const CHUNK: usize = 2048;

#[derive(Debug, Clone)]
pub struct Assignment {
    pub labels: Vec<Option<usize>>,    // (N,) cuboid index, None = outlier
    pub faces: Vec<Option<usize>>,     // (N,) face index 0..5, None = outlier
    pub costs: Vec<f64>,               // (N,) cost actually paid (<= c_out)
    pub face_support: Vec<[usize; 6]>, // (K,6) number of points on each face
}

impl Assignment {
    pub fn n_outliers(&self) -> usize {
        self.labels.iter().filter(|l| l.is_none()).count()
    }

    /// Number of points of each of the K boxes.
    pub fn counts(&self, k: usize) -> Vec<usize> {
        let mut counts = vec![0; k];
        for label in self.labels.iter().flatten() {
            counts[*label] += 1;
        }
        counts
    }
}

/// Cost E of ONE point (local coordinates `q`, world normal `normal`) for the 6 faces.
#[inline]
fn local_face_costs(
    cuboid: &Cuboid,
    face_normals: &[Vector3<f64>; 6],
    q: &Vector3<f64>,
    normal: Option<&Vector3<f64>>,
    inv_sigma2: f64,
    normal_weight: f64,
) -> [f64; 6] {
    let mut e = cuboid.local_face_squared_distances(q);
    for (f, value) in e.iter_mut().enumerate() {
        *value *= inv_sigma2;
        if let Some(n) = normal {
            *value += normal_weight * (1.0 - n.dot(&face_normals[f]).abs());
        }
    }
    e
}

/// (N,6) cost E of every point for every face of one cuboid (see module docstring).
pub fn face_costs(
    cuboid: &Cuboid,
    points: &[Point3<f64>],
    normals: Option<&[Vector3<f64>]>,
    sigma: f64,
    normal_weight: f64,
) -> Vec<[f64; 6]> {
    let face_normals = cuboid.face_normals();
    let inv_sigma2 = 1.0 / (sigma * sigma);
    let use_normals = normals.filter(|_| normal_weight > 0.0);
    points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let q = cuboid.point_to_local(p);
            local_face_costs(
                cuboid,
                &face_normals,
                &q,
                use_normals.map(|n| &n[i]),
                inv_sigma2,
                normal_weight,
            )
        })
        .collect()
}

/// (N,) cost of each point if this cuboid were the only box: min over its
/// faces, truncated at the outlier cost.
pub fn point_costs(
    cuboid: &Cuboid,
    points: &[Point3<f64>],
    normals: Option<&[Vector3<f64>]>,
    sigma: f64,
    normal_weight: f64,
    outlier_cost: f64,
) -> Vec<f64> {
    let face_normals = cuboid.face_normals();
    let inv_sigma2 = 1.0 / (sigma * sigma);
    let use_normals = normals.filter(|_| normal_weight > 0.0);
    let mut out = vec![0.0; points.len()];
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            let start = c * CHUNK;
            for (o, value) in chunk.iter_mut().enumerate() {
                let i = start + o;
                let q = cuboid.point_to_local(&points[i]);
                let e = local_face_costs(
                    cuboid,
                    &face_normals,
                    &q,
                    use_normals.map(|n| &n[i]),
                    inv_sigma2,
                    normal_weight,
                );
                *value = e
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
                    .min(outlier_cost);
            }
        });
    out
}

/// Cheapest (cuboid, face) of every point, or outlier. Also returns how many
/// points support each face of each box (faces with fewer than
/// `min_face_points` count as unobserved: 0); `set_face_support` copies that
/// onto the cuboids.
pub fn assign_points(
    points: &[Point3<f64>],
    cuboids: &[Cuboid],
    normals: Option<&[Vector3<f64>]>,
    sigma: f64,
    normal_weight: f64,
    outlier_cost: f64,
    min_face_points: usize,
) -> Assignment {
    let n = points.len();
    let k = cuboids.len();
    if k == 0 {
        return Assignment {
            labels: vec![None; n],
            faces: vec![None; n],
            costs: vec![outlier_cost; n],
            face_support: Vec::new(),
        };
    }
    let face_normals: Vec<[Vector3<f64>; 6]> = cuboids.iter().map(|c| c.face_normals()).collect();
    let inv_sigma2 = 1.0 / (sigma * sigma);
    let use_normals = normals.filter(|_| normal_weight > 0.0);

    // Column k*6 + f is the cost of face f of cuboid k; argmin takes the first minimum.
    let best: Vec<(usize, f64)> = (0..n)
        .into_par_iter()
        .with_min_len(CHUNK)
        .map(|i| {
            let mut best_index = 0usize;
            let mut best_cost = f64::INFINITY;
            for (b, cuboid) in cuboids.iter().enumerate() {
                let q = cuboid.point_to_local(&points[i]);
                let e = local_face_costs(
                    cuboid,
                    &face_normals[b],
                    &q,
                    use_normals.map(|nn| &nn[i]),
                    inv_sigma2,
                    normal_weight,
                );
                for (f, &cost) in e.iter().enumerate() {
                    // NaN never wins (np.argmin would pick it; boxes are always finite here)
                    if cost < best_cost {
                        best_cost = cost;
                        best_index = b * N_FACES + f;
                    }
                }
            }
            (best_index, best_cost)
        })
        .collect();

    let mut labels = Vec::with_capacity(n);
    let mut faces = Vec::with_capacity(n);
    let mut costs = Vec::with_capacity(n);
    let mut support = vec![[0usize; 6]; k];
    for (index, cost) in best {
        if cost > outlier_cost || !cost.is_finite() {
            labels.push(None);
            faces.push(None);
            costs.push(outlier_cost);
        } else {
            let (b, f) = (index / N_FACES, index % N_FACES);
            labels.push(Some(b));
            faces.push(Some(f));
            costs.push(cost);
            support[b][f] += 1;
        }
    }
    let face_support = support
        .into_iter()
        .map(|s| s.map(|v| if v >= min_face_points { v } else { 0 }))
        .collect();
    Assignment {
        labels,
        faces,
        costs,
        face_support,
    }
}

/// Store the face support of an assignment on its cuboids.
pub fn set_face_support(cuboids: &mut [Cuboid], assignment: &Assignment) {
    for (cuboid, support) in cuboids.iter_mut().zip(&assignment.face_support) {
        cuboid.face_support = *support;
    }
}

/// J = truncated assignment cost + beta * number of boxes.
pub fn objective(assignment: &Assignment, n_boxes: usize, penalty_per_box: f64) -> f64 {
    assignment.costs.iter().sum::<f64>() + penalty_per_box * n_boxes as f64
}
