//* Planar patches by region growing.
//*
//* Seeds are the flattest points (lowest PCA curvature, see preprocessing.py).
//* A region grows over the k-nearest-neighbour graph and accepts a neighbour p if
//*
//*     |n_p . n_region| >= cos(patch_angle_deg)                 (similar normal; sign-free)
//*     |(p - c_region) . n_region| <= max(3 sigma, spacing / 2)  (close to the region's plane)
//*
//* where (n_region, c_region) is the region's plane, refitted by PCA every time
//* the region grows by a factor ~1.6. High-curvature points (edges, corners) may
//* join a region but do not propagate it, so regions stop at box edges.
//*
//* Patches only propose candidate FACES. Nothing here decides which box a patch
//* belongs to; a patch may even span two boxes (coplanar faces of touching boxes).

use super::SegmentationParams;
use super::preprocessing::{self, LocalGeometry};
use crate::stats::{percentile, quantile_linear};
use kiddo::{ImmutableKdTree, dist::SquaredEuclidean};
use nalgebra::{DMatrix, Point3, Vector3};
use rand::{SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::num::NonZero;

#[derive(Debug, Clone)]
pub struct Patch {
    pub indices: Vec<usize>,  // indices of its points
    pub normal: Vector3<f64>, // unit plane normal (arbitrary sign)
    pub centroid: Point3<f64>,
    pub rms: f64, // RMS point-to-plane distance
    pub diameter: f64,
}

impl Patch {
    /// Least-squares plane through points: centroid, normal = eigenvector of the
    /// smallest covariance eigenvalue, RMS residual = sqrt(that eigenvalue).
    /// Returns: normal, centroid, rms
    pub fn new(indices: Vec<usize>, points: &[Point3<f64>]) -> Self {
        let (normal, centroid, rms) =
            Self::fit_plane(indices.iter().map(|&index| points[index as usize]));
        let diameter = Self::patch_diameter(indices.iter().map(|&index| points[index as usize]));
        Self {
            indices,
            normal,
            centroid,
            rms,
            diameter,
        }
    }

    /// Number of points of the patch.
    pub fn size(&self) -> usize {
        self.indices.len()
    }

    /// Least-squares plane (normal, centroid, rms). The covariance uses the
    /// unbiased divisor n - 1, like `np.cov` in the Python version.
    pub fn fit_plane(
        points: impl Iterator<Item = Point3<f64>> + ExactSizeIterator + Clone,
    ) -> (Vector3<f64>, Point3<f64>, f64) {
        let size = points.len();
        assert!(size > 0, "need at least one point");

        let centroid = points
            .clone()
            .map(|point| Vector3::from(point.coords))
            .sum::<Vector3<f64>>()
            / (size as f64);

        let cov = preprocessing::covariance_matrix(
            points.map(|point| point.into()),
            NonZero::try_from(size.saturating_sub(1).max(1)).unwrap(),
            centroid,
        );

        // Symmetric eigendecomposition
        let eigen = cov.symmetric_eigen();
        let min_idx = (0..3)
            .min_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]))
            .unwrap();
        let normal: Vector3<f64> = eigen.eigenvectors.column(min_idx).into_owned();
        let rms = eigen.eigenvalues[min_idx].max(0.0).sqrt();

        (normal, centroid.into(), rms)
    }
    /// Robust size of a patch: length of the 1%-99% bounding-box diagonal.
    pub fn patch_diameter(
        points: impl Iterator<Item = Point3<f64>> + ExactSizeIterator + Clone,
    ) -> f64 {
        let size = points.len();
        assert!(size > 0, "empty patch");

        let mut low = [0.0f64; 3];
        let mut high = [0.0f64; 3];
        for axis in 0..3 {
            let mut array: Vec<f64> = points.clone().map(|point| point.coords[axis]).collect();
            low[axis] = quantile_linear(&mut array, 0.01);
            high[axis] = quantile_linear(&mut array, 0.99);
        }

        ((high[0] - low[0]).powi(2) + (high[1] - low[1]).powi(2) + (high[2] - low[2]).powi(2))
            .sqrt()
    }
}

/// Return (patches, patch_labels): patch_labels[i] is the patch of point i, or None.
/// `mask` restricts the search to a subset of the points (used to look for
/// planes among the points no box explains yet).
pub fn extract_planar_patches(
    points: &[Point3<f64>],
    geometry: &LocalGeometry,
    sigma: f64,
    spacing: f64,
    params: &SegmentationParams,
    mask: Option<&[bool]>,
) -> (Vec<Patch>, Vec<Option<usize>>) {
    const FREE: i64 = -1;
    const NOT_ALLOWED: i64 = -2;
    let n = points.len();
    let active: Vec<bool> = match mask {
        Some(m) => m.to_vec(),
        None => vec![true; n],
    };
    // -1 = free, -2 = not allowed, >= 0 = patch id
    let mut labels: Vec<i64> = active
        .iter()
        .map(|&a| if a { FREE } else { NOT_ALLOWED })
        .collect();
    if !active.iter().any(|&a| a) {
        return (Vec::new(), vec![None; n]);
    }
    let curvature = &geometry.curvature;
    let mut active_curvature: Vec<f64> = (0..n)
        .filter(|&i| active[i])
        .map(|i| curvature[i])
        .collect();
    let seed_threshold = percentile(&mut active_curvature, params.seed_curvature_pct);
    let grow_threshold = percentile(&mut active_curvature, params.grow_curvature_pct);
    let seed_ok: Vec<bool> = (0..n)
        .map(|i| active[i] && curvature[i] <= seed_threshold)
        .collect();
    let grow_ok: Vec<bool> = (0..n).map(|i| curvature[i] <= grow_threshold).collect();
    let cos_threshold = params.patch_angle_deg.to_radians().cos();
    let dist_threshold = (params.patch_dist_sigmas * sigma).max(0.5 * spacing);
    let mut tried = vec![false; n]; // seeds whose region was too small

    // flattest points first
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| curvature[a].total_cmp(&curvature[b]));

    let normals = &geometry.normals;
    let mut patches: Vec<Patch> = Vec::new();
    for seed in order {
        if !seed_ok[seed] || labels[seed] != FREE || tried[seed] {
            continue;
        }
        let region_id = patches.len() as i64;
        labels[seed] = region_id;
        let mut members: Vec<usize> = vec![seed];
        let mut queue: VecDeque<usize> = VecDeque::from([seed]);
        let mut n_ref = normals[seed];
        let mut c_ref = points[seed];
        let mut next_refit = 10usize;
        while let Some(i) = queue.pop_front() {
            // breadth-first growth
            if i != seed && !grow_ok[i] {
                continue; // edge/corner point: joins, does not propagate
            }
            let mut had_free = false;
            for nb in geometry.neighbours_of(i) {
                if labels[nb] != FREE {
                    continue;
                }
                had_free = true;
                if normals[nb].dot(&n_ref).abs() >= cos_threshold
                    && (points[nb] - c_ref).dot(&n_ref).abs() <= dist_threshold
                {
                    labels[nb] = region_id;
                    members.push(nb);
                    queue.push_back(nb);
                }
            }
            if had_free && members.len() >= next_refit {
                // refit the region's plane
                let (n_new, c_new, _) = Patch::fit_plane(members.iter().map(|&m| points[m]));
                n_ref = if n_new.dot(&n_ref) >= 0.0 {
                    n_new
                } else {
                    -n_new
                };
                c_ref = c_new;
                next_refit = (next_refit as f64 * 1.6) as usize + 1;
            }
        }
        if members.len() < params.min_patch_points {
            // too small: free its points again
            for &m in &members {
                labels[m] = FREE;
                tried[m] = true;
            }
            continue;
        }
        patches.push(Patch::new(members, points));
    }

    let labels = labels
        .into_iter()
        .map(|l| if l >= 0 { Some(l as usize) } else { None })
        .collect();
    (patches, labels)
}

/// (P,P) approximate minimum distance between the point sets of two patches
/// (each patch is queried with a random subsample of at most max_query points).
pub fn patch_distances(
    points: &[Point3<f64>],
    patches: &[Patch],
    max_query: usize,
    seed: u64,
) -> DMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_patches = patches.len();
    let raw: Vec<Vec<[f64; 3]>> = patches
        .iter()
        .map(|patch| {
            patch
                .indices
                .iter()
                .map(|&i| points[i].coords.into())
                .collect()
        })
        .collect();
    let trees: Vec<ImmutableKdTree<f64, 3>> = raw
        .par_iter()
        .map(|r| ImmutableKdTree::new_from_slice(r).expect("Couldn't construct KdTree"))
        .collect();
    let samples: Vec<Vec<[f64; 3]>> = raw
        .iter()
        .map(|r| {
            if r.len() > max_query {
                index::sample(&mut rng, r.len(), max_query)
                    .into_iter()
                    .map(|i| r[i])
                    .collect()
            } else {
                r.clone()
            }
        })
        .collect();
    let pairs: Vec<(usize, usize)> = (0..n_patches)
        .flat_map(|a| ((a + 1)..n_patches).map(move |b| (a, b)))
        .collect();
    let values: Vec<f64> = pairs
        .par_iter()
        .map(|&(a, b)| {
            samples[b]
                .iter()
                .map(|q| {
                    trees[a]
                        .query(q)
                        .nearest_one::<SquaredEuclidean<f64>>()
                        .execute()
                        .distance
                })
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .collect();
    let mut distances = DMatrix::zeros(n_patches, n_patches);
    for (&(a, b), v) in pairs.iter().zip(values) {
        distances[(a, b)] = v;
        distances[(b, a)] = v;
    }
    distances
}
