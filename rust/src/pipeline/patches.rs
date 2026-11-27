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

use super::preprocessing;
use nalgebra::{Point3, Vector3};
use std::num::NonZero;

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

    fn fit_plane(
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
            NonZero::try_from(size).unwrap(),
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
    fn patch_diameter(
        points: impl Iterator<Item = Point3<f64>> + ExactSizeIterator + Clone,
    ) -> f64 {
        let size = points.len();
        assert!(size > 0, "empty patch");

        let mut low = [0.0f64; 3];
        let mut high = [0.0f64; 3];
        for axis in 0..3 {
            let mut array: Vec<f64> = points.clone().map(|point| point.coords[axis]).collect();
            array.sort_by(|a, b| a.partial_cmp(b).unwrap());
            low[axis] = quantile_linear(&mut array, 0.01);
            high[axis] = quantile_linear(&mut array, 0.99);
        }

        ((high[0] - low[0]).powi(2) + (high[1] - low[1]).powi(2) + (high[2] - low[2]).powi(2))
            .sqrt()
    }
}

fn quantile_linear(array: &mut [f64], quantile: f64) -> f64 {
    let size = array.len();
    if size == 1 {
        return array[0];
    }

    let pos = quantile * (size as f64 - 1.0);
    let low_index = pos.floor() as usize;
    let high_index = pos.ceil() as usize;

    let (_, low_val, higher) = array.select_nth_unstable_by(low_index, f64::total_cmp);
    let low_val = *low_val;

    if low_index == high_index {
        return low_val;
    }
    let high_val = higher.iter().copied().min_by(f64::total_cmp).unwrap();

    let t = pos - (low_index as f64);

    low_val * (1.0 - t) + high_val * t
}
