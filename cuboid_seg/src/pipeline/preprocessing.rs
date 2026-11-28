//! Data scales, PCA normals and curvature.
//!
//! PCA of a neighbourhood
//! ---
//! For each point, take its k nearest neighbours x_1..x_k, their mean m and the
//! covariance  C = (1/k) sum_i (x_i - m)(x_i - m)^T  with eigenvalues
//! l0 <= l1 <= l2 and eigenvectors v0, v1, v2. Then
//! ```text
//!     normal      n = v0                      (direction of least spread)
//!     curvature   c = l0 / (l0 + l1 + l2)     ("surface variation": 0 on a plane,
//!                                              up to 1/3 for isotropic scatter)
//!     local noise     sqrt(l0)                (out-of-plane spread)
//! ```
//! PCA cannot tell n from -n. Nothing in the package needs the sign: costs use
//! |n . n_face| and candidate boxes choose signs from the geometry (convexity).

use std::num::NonZero;

use crate::stats::median;
use kiddo::{ImmutableKdTree, dist::SquaredEuclidean};
use nalgebra::{DMatrix, Dyn, Matrix3, Point3, RowVector, Vector3};
use rand::{SeedableRng, rngs::StdRng, seq::IndexedRandom};
use rayon::prelude::*;

pub type PointKdTree = ImmutableKdTree<f64, 3>;

pub struct PreprocessedPointCloud {
    pub raw_points: Vec<[f64; 3]>,
    pub tree: PointKdTree,
    pub local_geometry: LocalGeometry,
    pub spacing: f64,
    pub sigma: f64,
    pub surface_indices: Vec<usize>,
}

impl PreprocessedPointCloud {
    /// `k`: neighbours for the PCA normals; `sample`: points used to estimate the
    /// spacing; `spacing`: user-given spacing (None = estimate it). The noise
    /// `sigma` stored here is the raw estimate (the pipeline applies the floor).
    pub fn new(
        points: &[Point3<f64>],
        k: usize,
        sample: usize,
        seed: u64,
        spacing: Option<f64>,
    ) -> Self {
        let raw_points: Vec<[f64; 3]> = points.iter().map(|p| p.coords.into()).collect();
        let tree: PointKdTree =
            ImmutableKdTree::new_from_slice(&raw_points).expect("Couldn't construct KdTree");

        let spacing = spacing
            .filter(|s| *s > 0.0)
            .unwrap_or_else(|| Self::estimate_spacing(&raw_points, &tree, sample, seed));
        let local_geometry = LocalGeometry::new(&raw_points, &tree, k);
        let sigma = local_geometry.estimate_noise();
        let surface_indices = Self::surface_mask(&raw_points, &tree, spacing, 6, 3.0);

        Self {
            raw_points,
            tree,
            local_geometry,
            spacing,
            sigma,
            surface_indices,
        }
    }
    /// Typical point spacing: median distance to the nearest neighbour
    /// (computed on a random subsample of at most `sample` points).
    pub fn estimate_spacing(
        points: &[[f64; 3]],
        tree: &PointKdTree,
        sample: usize,
        seed: u64,
    ) -> f64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let amount = sample.min(points.len());
        let sampled: Vec<[f64; 3]> = points.sample(&mut rng, amount).cloned().collect();

        let results = tree
            .query_batch(&sampled)
            .nearest_n::<SquaredEuclidean<f64>>(NonZero::new(2).unwrap())
            .execute();
        let mut distances: Vec<f64> = results
            .iter()
            .map(|result| result[1].distance.sqrt())
            .collect();

        median(&mut distances)
    }

    /// Indices of the points on a densely sampled surface (their k-th neighbour
    /// is within factor * spacing); isolated points such as stray outliers are
    /// left out. Only surface points count as evidence that a candidate box is wrong.
    pub fn surface_mask(
        points: &[[f64; 3]],
        tree: &PointKdTree,
        spacing: f64,
        k: usize,
        factor: f64,
    ) -> Vec<usize> {
        let results = tree
            .query_batch(points)
            .nearest_n::<SquaredEuclidean<f64>>(NonZero::try_from(k + 1).expect("k should be > 0"))
            .execute();
        results
            .iter()
            .enumerate()
            .filter_map(|(i, result)| -> Option<usize> {
                let Some(query) = result.last() else {
                    return None;
                };
                if query.distance <= (factor * spacing).powi(2) {
                    return Some(i);
                }
                None
            })
            .collect()
    }
}

pub struct LocalGeometry {
    pub normals: Vec<Vector3<f64>>, // (N,3) unit normals, arbitrary sign
    pub curvature: Vec<f64>,        // (N,) l0 / (l0 + l1 + l2)
    pub neighbours: DMatrix<usize>, // (N,k) indices of the k nearest neighbours (incl. the point itself)
    pub local_sigma: Vec<f64>,      // (N,) sqrt(l0)
    pub k: NonZero<usize>,
}

impl LocalGeometry {
    /// The k nearest neighbours of point i (including i itself), nearest first.
    pub fn neighbours_of(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.neighbours.ncols()).map(move |c| self.neighbours[(i, c)])
    }
}

/// PCA normal, curvature and local noise of every point (see module docstring).
impl LocalGeometry {
    pub fn new(points: &[[f64; 3]], tree: &PointKdTree, k: usize) -> LocalGeometry {
        assert!(k >= 3);
        assert!(points.len() >= k);
        let k = NonZero::try_from(k).expect("Impossible to reach state");

        let results = tree
            .query_batch(points)
            .nearest_n::<SquaredEuclidean<f64>>(k)
            .execute()
            .into_nested_vec();

        // PCA of every neighbourhood, in parallel (order is preserved).
        let per_point: Vec<(Vector3<f64>, f64, f64)> = results
            .par_iter()
            .map(|result| {
                let neighbours_centroid: Vector3<f64> =
                    result.iter().fold(Vector3::zeros(), |acc, r| {
                        acc + Vector3::from(points[r.item as usize])
                    }) / (k.get() as f64);

                let cov = covariance_matrix(
                    result.iter().map(|r| points[r.item as usize]),
                    k,
                    neighbours_centroid,
                );

                // Eigen decomposition.
                let eigen = cov.symmetric_eigen();

                // Find smallest eigenvalue (not assuming sorted order).
                let min_idx = (0..3)
                    .min_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]))
                    .unwrap();

                let lambda_min = eigen.eigenvalues[min_idx].max(0.0);

                let lambda_sum = eigen.eigenvalues.iter().map(|v| v.max(0.0)).sum::<f64>();

                // Eigenvector corresponding to smallest eigenvalue.
                let normal = eigen.eigenvectors.column(min_idx).into_owned();
                (
                    normal,
                    lambda_min / lambda_sum.max(1e-300),
                    lambda_min.sqrt(),
                )
            })
            .collect();

        let mut normals: Vec<Vector3<f64>> = Vec::with_capacity(points.len());
        let mut curvature: Vec<f64> = Vec::with_capacity(points.len());
        let mut neighbours: DMatrix<usize> = DMatrix::zeros(points.len(), k.into());
        let mut local_sigma: Vec<f64> = Vec::with_capacity(points.len());
        for (i, (result, (normal, curv, sig))) in results.iter().zip(per_point).enumerate() {
            normals.push(normal);
            curvature.push(curv);
            local_sigma.push(sig);
            neighbours.set_row(
                i,
                &RowVector::<_, Dyn, _>::from_iterator(
                    k.into(),
                    result.iter().map(|r| r.item as usize),
                ),
            );
        }
        LocalGeometry {
            normals,
            curvature,
            neighbours,
            local_sigma,
            k,
        }
    }
    /// Surface noise sigma: median local noise sqrt(l0) over the flattest half of
    /// the neighbourhoods (so edges and corners do not inflate it). A plane fitted
    /// to k points absorbs 3 degrees of freedom, hence the factor sqrt(k / (k - 3)).
    pub fn estimate_noise(&self) -> f64 {
        let median_curvature = median(&mut self.curvature.clone());
        let mut local_noise: Vec<f64> = self
            .local_sigma
            .iter()
            .zip(self.curvature.iter())
            .filter(|(_, curvature)| **curvature <= median_curvature)
            .map(|(&local_sigma, _)| local_sigma)
            .collect();

        let k = self.k.get() as f64;
        median(&mut local_noise) * f64::sqrt(k / (k - 3.0).max(1.0))
    }
}

/// Covariance (1/k) sum (x - m)(x - m)^T of the points around `neighbours_centroid`.
/// `k` is the divisor (number of points, or number - 1 for the unbiased version).
pub fn covariance_matrix(
    points: impl Iterator<Item = [f64; 3]>,
    k: NonZero<usize>,
    neighbours_centroid: nalgebra::Matrix<
        f64,
        nalgebra::Const<3>,
        nalgebra::Const<1>,
        nalgebra::ArrayStorage<f64, 3, 1>,
    >,
) -> nalgebra::Matrix3<f64> {
    let mut cov = Matrix3::zeros();
    for point in points {
        let delta: Vector3<f64> = Vector3::from(point) - neighbours_centroid;
        cov += delta * delta.transpose();
    }
    cov /= k.get() as f64;
    cov
}
