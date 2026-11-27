//* The full pipeline:  result = segment_cuboids(points)
//*
//* Input: one foreground cluster (one box, or a group of touching boxes) as an
//* (N, 3) array, possibly merged from several viewpoints and noisy, without
//* normals or colours.
//*
//* Steps
//* ---
//* 1. Scales: point spacing and surface noise sigma (preprocessing.py).
//* 2. PCA normals and curvature (preprocessing.py).
//* 3. Planar patches by region growing (patches.py).
//* 4. Initial boxes from pairs/triples of perpendicular patches + model selection
//*   (initialization.py).
//* 5. Generalised Lloyd iteration: assign points <-> refit boxes (lloyd.py).
//* 6. Number of boxes (estimate_number_of_boxes), repeated until nothing changes:
//*      ADD    look for planar patches among the points no box explains, build
//*             candidates using them, try the best one;
//*      MERGE  replace two parallel boxes (typically one box split in two pieces)
//*             by the box enclosing both;
//*      PRUNE  remove the box whose removal lowers J the most.
//*    Each change is kept only if it lowers the objective
//*    ```latex
//*       J = sum_i min(cost_i, c_out) + beta * n_boxes,
//*    ```
//*   so a box is worth adding only if it explains about min_box_points points
//*   that would otherwise be outliers (beta = c_out * min_box_points).

use crate::{cuboid::Cuboid, pipeline::preprocessing::PreprocessedPointCloud};
use nalgebra::{Point3, Vector3};

mod initialization;
pub mod patches;
pub mod preprocessing;

#[derive(Debug, Clone)]
pub struct SegmentationParams {
    // --- scales (None = estimate from the data) ---
    pub spacing: Option<f64>,
    pub sigma: Option<f64>,
    pub sigma_floor_spacing: f64,

    // --- preprocessing ---
    pub knn_k: usize,
    pub noise_sample_size: usize,

    // --- planar patches (region growing) ---
    pub patch_angle_deg: f64,
    pub patch_dist_sigmas: f64,
    pub seed_curvature_pct: f64,
    pub grow_curvature_pct: f64,
    pub min_patch_points: usize,

    // --- cuboid candidates ---
    pub perpendicular_tol_deg: f64,
    pub adjacency_spacings: f64,
    pub near_fraction: f64,
    pub extent_percentile: f64,
    pub max_overlap: f64,
    pub n_starts: usize,
    pub max_violation_fraction: f64,

    // --- assignment ---
    pub normal_weight: f64,
    pub outlier_sigmas: f64,

    // --- cuboid optimisation ---
    pub robust_loss: String,
    pub robust_scale: f64,
    pub normal_residual_weight: f64,
    pub tightness_weight: f64,
    pub interior_weight: f64,
    pub min_half_extent_spacings: f64,
    pub max_points_opt: usize,
    pub max_nfev: usize,

    // --- Lloyd iterations ---
    pub max_iter: usize,
    pub anneal_start: f64,
    pub anneal_decay: f64,
    pub label_change_tol: f64,
    pub param_change_tol: f64,
    pub stall_rel_tol: f64,
    pub stall_patience: usize,
    pub min_box_points: usize,

    // --- number of boxes (add / merge / prune) ---
    pub box_penalty: Option<f64>,
    pub max_add_rounds: usize,
    pub merge_angle_deg: f64,
    pub merge_max_gap: f64,

    // --- random seed ---
    pub seed: u64,
}

impl Default for SegmentationParams {
    fn default() -> Self {
        Self {
            // scales
            spacing: None,
            sigma: None,
            sigma_floor_spacing: 0.25,

            // preprocessing
            knn_k: 20,
            noise_sample_size: 5000,

            // planar patches
            patch_angle_deg: 12.0,
            patch_dist_sigmas: 3.0,
            seed_curvature_pct: 50.0,
            grow_curvature_pct: 85.0,
            min_patch_points: 40,

            // cuboid candidates
            perpendicular_tol_deg: 12.0,
            adjacency_spacings: 6.0,
            near_fraction: 1.0,
            extent_percentile: 0.5,
            max_overlap: 0.2,
            n_starts: 15,
            max_violation_fraction: 0.05,

            // assignment
            normal_weight: 4.0,
            outlier_sigmas: 3.5,

            // cuboid optimisation
            robust_loss: "soft_l1".to_string(),
            robust_scale: 1.5,
            normal_residual_weight: 2.0,
            tightness_weight: 0.3,
            interior_weight: 1.0,
            min_half_extent_spacings: 1.0,
            max_points_opt: 3000,
            max_nfev: 60,

            // Lloyd iterations
            max_iter: 15,
            anneal_start: 3.0,
            anneal_decay: 0.6,
            label_change_tol: 0.002,
            param_change_tol: 0.25,
            stall_rel_tol: 1e-3,
            stall_patience: 2,
            min_box_points: 150,

            // number of boxes
            box_penalty: None,
            max_add_rounds: 5,
            merge_angle_deg: 4.0,
            merge_max_gap: 1.0,

            // random seed
            seed: 0,
        }
    }
}

impl SegmentationParams {
    /// Cost paid by an outlier:
    /// c_out = outlier_sigmas^2
    pub fn outlier_cost(&self) -> f64 {
        self.outlier_sigmas.powi(2)
    }

    /// Model-complexity penalty beta per box.
    ///
    /// Default: c_out * min_box_points.
    /// A new box must explain approximately min_box_points
    /// otherwise-unexplained points.
    pub fn penalty_per_box(&self) -> f64 {
        self.box_penalty
            .unwrap_or_else(|| self.outlier_cost() * self.min_box_points as f64)
    }
}

struct SegmentationResult {
    cuboids: Vec<Cuboid>,         // fitted Cuboid objects (cuboid.label = its index)
    labels: Vec<usize>,           // (N,) box index of each point, -1 = outlier
    faces: Vec<usize>,            // (N,) face index 0..5 of each point, -1 = outlier
    objective: f64,               // final J
    sigma: f64,                   // noise scale used
    spacing: f64,                 // point spacing used
    normals: Vec<Vector3<f64>>,   // (N,3) PCA normals (arbitrary sign)
    patches: Vec<u8>,             // planar patches of the initialisation
    patch_labels: Vec<usize>,     // (N,) patch index of each point, -1 = none
    initial_cuboids: Vec<Cuboid>, // boxes chosen by the initialisation (before Lloyd)
}

///Segment one foreground point cluster into cuboids.
///
///points  : (N, 3) float array (any units)
///params  : SegmentationParams; the defaults adapt to the data's scale
///verbose : print the steps at the end (they are always in result.log)
///
///Returns a SegmentationResult: result.cuboids (centre, rotation, half-extents
///of each box) and result.labels (box of each point, -1 = outlier).
fn segment_cuboids(points: &[Point3<f64>], parameter: SegmentationParams) {
    let preprocessed_cloud = PreprocessedPointCloud::new(
        points,
        parameter.knn_k,
        parameter.noise_sample_size,
        parameter.seed,
    );
    let spacing = parameter.spacing.unwrap_or(preprocessed_cloud.spacing);
    let sigma = parameter.sigma.unwrap_or(preprocessed_cloud.sigma);
}
// fn segment_cuboids(points: &[Point3<f64>], params: u8) -> SegmentationResult {}
