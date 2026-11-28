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

use crate::cuboid::Cuboid;
use crate::pipeline::{
    assignment::{assign_points, objective},
    initialization::{
        Candidate, candidate_from_single_patch, count_inside, generate_candidates,
        initialize_cuboids, select_candidates, volume_overlap,
    },
    lloyd::{LloydResult, MIN_FACE_POINTS, Snapshot, generalized_lloyd},
    patches::{Patch, extract_planar_patches},
    preprocessing::{LocalGeometry, PreprocessedPointCloud},
};
use nalgebra::{Matrix3, Point3, Vector3};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::LazyLock;
use std::time::Instant;

pub mod assignment;
pub mod initialization;
pub mod least_squares;
pub mod lloyd;
pub mod optimization;
pub mod patches;
pub mod preprocessing;

/// All tunable parameters in one place (see params.py in the Python package).
///
/// Distances are expressed RELATIVE to two scales measured from the data
/// (spacing and sigma), so the defaults work whatever the units.
/// Deserialises from JSON with every field optional (missing = default); the
/// Python name `knn_normals` is accepted for `knn_k`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentationParams {
    // --- scales (None = estimate from the data) ---
    pub spacing: Option<f64>,
    pub sigma: Option<f64>,
    pub sigma_floor_spacing: f64,

    // --- preprocessing ---
    #[serde(alias = "knn_normals")]
    pub knn_k: usize, // neighbours for PCA normals and curvature
    pub noise_sample_size: usize, // points sampled to estimate the spacing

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
    /// Check the values that would otherwise fail deep inside the pipeline.
    pub fn validate(&self) -> Result<(), String> {
        optimization::RobustLoss::parse(&self.robust_loss)?;
        if self.knn_k < 3 {
            return Err(format!("knn_k must be >= 3, got {}", self.knn_k));
        }
        if self.max_iter == 0 {
            return Err("max_iter must be >= 1".into());
        }
        for (name, v) in [
            ("outlier_sigmas", self.outlier_sigmas),
            ("robust_scale", self.robust_scale),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("{name} must be a positive number, got {v}"));
            }
        }
        if !(0.0..50.0).contains(&self.extent_percentile) {
            return Err(format!(
                "extent_percentile must be in [0, 50), got {}",
                self.extent_percentile
            ));
        }
        Ok(())
    }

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

pub struct SegmentationResult {
    pub cuboids: Vec<Cuboid>, // fitted Cuboid objects (cuboid.label = its index)
    pub labels: Vec<Option<usize>>, // (N,) box index of each point, None = outlier
    pub faces: Vec<Option<usize>>, // (N,) face index 0..5 of each point, None = outlier
    pub objective: f64,       // final J
    pub sigma: f64,           // noise scale used
    pub spacing: f64,         // point spacing used
    pub normals: Vec<Vector3<f64>>, // (N,3) PCA normals (arbitrary sign)
    pub patches: Vec<Patch>,  // planar patches of the initialisation
    pub patch_labels: Vec<Option<usize>>, // (N,) patch index of each point, None = none
    pub initial_cuboids: Vec<Cuboid>, // boxes chosen by the initialisation (before Lloyd)
    pub history: Vec<Snapshot>, // Lloyd snapshots of all rounds, in order
    pub log: Vec<String>,     // the steps, in words
    pub timings: Vec<(String, f64)>, // wall-clock seconds of each stage
}

impl SegmentationResult {
    pub fn n_boxes(&self) -> usize {
        self.cuboids.len()
    }

    /// Indices of the points assigned to box k.
    pub fn points_of(&self, k: usize) -> Vec<usize> {
        self.labels
            .iter()
            .enumerate()
            .filter(|(_, l)| **l == Some(k))
            .map(|(i, _)| i)
            .collect()
    }
}

// ----------------------------------------------------------------------------------------
// Helpers for merging two boxes
// ----------------------------------------------------------------------------------------

/// The 24 signed permutation matrices with det +1: a box (R, h) is the same
/// box as (R @ P, |P|^T h) for each of them.
fn box_symmetries() -> Vec<Matrix3<f64>> {
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut mats = Vec::with_capacity(24);
    for perm in perms {
        for bits in 0..8 {
            let signs = [
                if bits & 4 == 0 { 1.0 } else { -1.0 },
                if bits & 2 == 0 { 1.0 } else { -1.0 },
                if bits & 1 == 0 { 1.0 } else { -1.0 },
            ];
            let mut m = Matrix3::zeros();
            for col in 0..3 {
                m[(perm[col], col)] = signs[col];
            }
            if m.determinant() > 0.0 {
                mats.push(m);
            }
        }
    }
    mats
}

static SYMMETRIES: LazyLock<Vec<Matrix3<f64>>> = LazyLock::new(box_symmetries);

/// Rotation angle between two box frames, modulo the box symmetries:
/// min over P of arccos((trace(Ra^T Rb P) - 1) / 2).
pub fn symmetric_angle_deg(a: &Cuboid, b: &Cuboid) -> f64 {
    let relative = a.rotation.matrix().transpose() * b.rotation.matrix();
    let best_cos = SYMMETRIES
        .iter()
        .map(|p| ((relative * p).trace() - 1.0) / 2.0)
        .fold(f64::NEG_INFINITY, f64::max);
    best_cos.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Smallest box, in the frame of the larger of the two, containing both.
pub fn merged_box(a: &Cuboid, b: &Cuboid) -> Option<Cuboid> {
    let reference = if a.volume() >= b.volume() { a } else { b };
    let mut lo = Vector3::repeat(f64::INFINITY);
    let mut hi = Vector3::repeat(f64::NEG_INFINITY);
    for corner in a.corners().iter().chain(b.corners().iter()) {
        let q = reference.point_to_local(corner);
        lo = lo.inf(&q);
        hi = hi.sup(&q);
    }
    let center = reference.point_to_world(&((lo + hi) / 2.0));
    Cuboid::new(center, *reference.rotation.matrix(), (hi - lo) / 2.0).ok()
}

/// Approximate distance between two boxes (0 if touching or overlapping):
/// smallest signed distance to b of an n x n grid on each face of a.
pub fn box_gap(a: &Cuboid, b: &Cuboid, n: usize) -> f64 {
    let g: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
        .collect();
    let mut min_sd = f64::INFINITY;
    for j in 0..3 {
        let others: Vec<usize> = (0..3).filter(|&l| l != j).collect();
        for s in [-1.0, 1.0] {
            for &u in &g {
                for &v in &g {
                    let mut q = Vector3::zeros();
                    q[j] = s;
                    q[others[0]] = u;
                    q[others[1]] = v;
                    let world = a.point_to_world(&q.component_mul(&a.half_extensions));
                    min_sd = min_sd.min(b.signed_distance_point(&world));
                }
            }
        }
    }
    min_sd.max(0.0)
}

// ----------------------------------------------------------------------------------------
// Number of boxes: add / merge / prune
// ----------------------------------------------------------------------------------------

/// Data shared by the add / merge / prune steps.
struct Context<'a> {
    points: &'a [Point3<f64>],
    normals: Option<&'a [Vector3<f64>]>,
    geometry: &'a LocalGeometry,
    patches: &'a [Patch],
    evidence: &'a [Point3<f64>],
    sigma: f64,
    spacing: f64,
    params: &'a SegmentationParams,
    keep_history: bool,
}

impl Context<'_> {
    fn lloyd(&self, cuboids: &[Cuboid], stage: &str) -> LloydResult {
        generalized_lloyd(
            self.points,
            cuboids,
            self.normals,
            self.sigma,
            self.spacing,
            self.params,
            stage,
            self.keep_history,
        )
    }

    fn objective_of(&self, cuboids: &[Cuboid]) -> f64 {
        let p = self.params;
        let asg = assign_points(
            self.points,
            cuboids,
            self.normals,
            self.sigma,
            p.normal_weight,
            p.outlier_cost(),
            MIN_FACE_POINTS,
        );
        objective(&asg, cuboids.len(), p.penalty_per_box())
    }

    /// Look for planar structure among the unexplained points and try the best
    /// new box built from it. Returns the improved result, or None.
    fn try_add(
        &self,
        best: &LloydResult,
        round: usize,
        log: &mut Vec<String>,
    ) -> Option<LloydResult> {
        let p = self.params;
        let out: Vec<bool> = best.assignment.labels.iter().map(|l| l.is_none()).collect();
        let n_out = out.iter().filter(|&&o| o).count();
        if n_out < p.min_box_points {
            return None;
        }
        let (new_patches, _) = extract_planar_patches(
            self.points,
            self.geometry,
            self.sigma,
            self.spacing,
            p,
            Some(&out),
        );
        if new_patches.is_empty() {
            return None;
        }
        let n_old = self.patches.len();
        let mut all_patches: Vec<Patch> = self.patches.to_vec();
        all_patches.extend(new_patches.iter().cloned());
        let new_ids: HashSet<usize> = (n_old..all_patches.len()).collect();
        let mut candidates = generate_candidates(
            self.points,
            &all_patches,
            self.spacing,
            self.sigma,
            p,
            Some(&new_ids),
        );
        let out_idx: Vec<usize> = (0..out.len()).filter(|&i| out[i]).collect();
        for (i, patch) in new_patches.iter().enumerate() {
            // one-face hypotheses
            if let Some(cuboid) = candidate_from_single_patch(
                self.points,
                patch,
                &out_idx,
                self.spacing,
                self.sigma,
                p,
            ) {
                candidates.push(Candidate {
                    cuboid,
                    patch_ids: vec![n_old + i],
                });
            }
        }
        let (chosen, _) = select_candidates(
            self.points,
            self.normals,
            &candidates,
            self.sigma,
            self.spacing,
            p,
            Some(&best.assignment.costs),
            &best.cuboids,
            Some(1),
            Some(self.evidence),
        );
        let first = chosen.into_iter().next()?;
        let mut boxes = best.cuboids.clone();
        boxes.push(first.cuboid);
        let trial = self.lloyd(&boxes, &format!("add{round}"));
        if trial.objective < best.objective - 1e-6 {
            log.push(format!(
                "round {round}: added a box (J {:.0} -> {:.0})",
                best.objective, trial.objective
            ));
            return Some(trial);
        }
        log.push(format!(
            "round {round}: candidate box rejected (J would be {:.0})",
            trial.objective
        ));
        None
    }

    /// Replace two parallel, nearby boxes by the box enclosing both, if that box
    /// overlaps no other box, contains no surface points and lowers J.
    /// Returns the improved result, or None.
    fn try_merge(
        &self,
        best: &LloydResult,
        round: usize,
        log: &mut Vec<String>,
    ) -> Option<LloydResult> {
        let p = self.params;
        let depth = 3.0 * self.sigma + 2.0 * self.spacing;
        let boxes = &best.cuboids;
        for a in 0..boxes.len() {
            for b in (a + 1)..boxes.len() {
                let (ba, bb) = (&boxes[a], &boxes[b]);
                let size = ba.dimensions().max().max(bb.dimensions().max());
                if symmetric_angle_deg(ba, bb) > p.merge_angle_deg
                    || box_gap(ba, bb, 7) > p.merge_max_gap * size
                {
                    continue;
                }
                let Some(merged) = merged_box(ba, bb) else {
                    continue;
                };
                let rest: Vec<Cuboid> = boxes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != a && *i != b)
                    .map(|(_, c)| c.clone())
                    .collect();
                let n_explained = best
                    .assignment
                    .labels
                    .iter()
                    .filter(|l| **l == Some(a) || **l == Some(b))
                    .count();
                if count_inside(&merged, self.evidence, depth) as f64
                    > p.max_violation_fraction * n_explained as f64
                    || rest
                        .iter()
                        .any(|c| volume_overlap(&merged, c, depth) > p.max_overlap)
                {
                    continue;
                }
                let mut candidate_set = rest.clone();
                candidate_set.push(merged);
                if self.objective_of(&candidate_set) > best.objective + p.penalty_per_box() {
                    continue; // hopeless: skip the Lloyd run
                }
                let trial = self.lloyd(&candidate_set, &format!("merge{round}"));
                if trial.objective < best.objective - 1e-6 {
                    log.push(format!(
                        "round {round}: merged boxes {a} and {b} (J {:.0} -> {:.0})",
                        best.objective, trial.objective
                    ));
                    return Some(trial);
                }
            }
        }
        None
    }

    /// Remove the box whose removal lowers J the most (if any does).
    fn try_prune(
        &self,
        best: &LloydResult,
        round: usize,
        log: &mut Vec<String>,
    ) -> Option<LloydResult> {
        if best.cuboids.len() < 2 {
            return None;
        }
        let without = |k: usize| -> Vec<Cuboid> {
            best.cuboids
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, c)| c.clone())
                .collect()
        };
        let js: Vec<f64> = (0..best.cuboids.len())
            .map(|k| self.objective_of(&without(k)))
            .collect();
        let mut k = 0;
        for i in 1..js.len() {
            if js[i] < js[k] {
                k = i;
            }
        }
        if js[k] >= best.objective - 1e-6 {
            return None;
        }
        let trial = self.lloyd(&without(k), &format!("prune{round}"));
        log.push(format!(
            "round {round}: removed box {k} (J {:.0} -> {:.0})",
            best.objective, trial.objective
        ));
        Some(trial)
    }

    /// Rounds of ADD, then MERGE (a successful merge starts a new round), then
    /// PRUNE, until a round changes nothing or max_add_rounds is reached.
    fn estimate_number_of_boxes(
        &self,
        lloyd: LloydResult,
        history: &mut Vec<Snapshot>,
        log: &mut Vec<String>,
    ) -> LloydResult {
        let mut best = lloyd;
        for round in 1..=self.params.max_add_rounds {
            let mut changed = false;
            if let Some(trial) = self.try_add(&best, round, log) {
                history.extend(trial.history.iter().cloned());
                best = trial;
                changed = true;
            }
            if let Some(trial) = self.try_merge(&best, round, log) {
                history.extend(trial.history.iter().cloned());
                best = trial;
                continue;
            }
            if let Some(trial) = self.try_prune(&best, round, log) {
                history.extend(trial.history.iter().cloned());
                best = trial;
                changed = true;
            }
            if !changed {
                break;
            }
        }
        best
    }
}

// ----------------------------------------------------------------------------------------
// Entry point
// ----------------------------------------------------------------------------------------

///Segment one foreground point cluster into cuboids.
///
///points  : (N, 3) points (any units)
///params  : SegmentationParams; the defaults adapt to the data's scale
///
///Returns a SegmentationResult: result.cuboids (centre, rotation, half-extents
///of each box) and result.labels (box of each point, None = outlier).
///The steps are in result.log; result.history has the Lloyd snapshots.
pub fn segment_cuboids(
    points: &[Point3<f64>],
    parameter: &SegmentationParams,
) -> SegmentationResult {
    segment_cuboids_with(points, parameter, true)
}

/// Like `segment_cuboids`; `keep_history = false` skips the Lloyd snapshots.
pub fn segment_cuboids_with(
    points: &[Point3<f64>],
    parameter: &SegmentationParams,
    keep_history: bool,
) -> SegmentationResult {
    let p = parameter;
    let mut log: Vec<String> = Vec::new();
    let mut timings: Vec<(String, f64)> = Vec::new();
    let mut clock = Instant::now();
    let mut lap = |name: &str, timings: &mut Vec<(String, f64)>| {
        timings.push((name.to_string(), clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };

    let preprocessed_cloud = PreprocessedPointCloud::new(
        points,
        parameter.knn_k,
        parameter.noise_sample_size,
        parameter.seed,
        parameter.spacing,
    );
    let spacing = preprocessed_cloud.spacing;
    let sigma = parameter.sigma.filter(|s| *s > 0.0).unwrap_or_else(|| {
        preprocessed_cloud
            .sigma
            .max(p.sigma_floor_spacing * spacing)
    });
    let geometry = &preprocessed_cloud.local_geometry;
    let normals: &[Vector3<f64>] = &geometry.normals;
    // dense surface points, for "inside" tests
    let evidence: Vec<Point3<f64>> = preprocessed_cloud
        .surface_indices
        .iter()
        .map(|&i| points[i])
        .collect();
    log.push(format!(
        "{} points, spacing {:.4}, sigma {:.4}",
        points.len(),
        spacing,
        sigma
    ));
    lap("preprocessing", &mut timings);

    let (patches, patch_labels) = extract_planar_patches(points, geometry, sigma, spacing, p, None);
    lap("patches", &mut timings);
    let initial = initialize_cuboids(
        points,
        Some(normals),
        &patches,
        sigma,
        spacing,
        p,
        Some(&evidence),
    );
    log.push(format!(
        "{} planar patches -> {} initial boxes",
        patches.len(),
        initial.len()
    ));
    lap("initialization", &mut timings);

    let context = Context {
        points,
        normals: Some(normals),
        geometry,
        patches: &patches,
        evidence: &evidence,
        sigma,
        spacing,
        params: p,
        keep_history,
    };
    let mut history: Vec<Snapshot> = Vec::new();
    let res = context.lloyd(&initial, "init");
    history.extend(res.history.iter().cloned());
    log.push(format!(
        "Lloyd: {} iterations, J = {:.0}, {} boxes, {} outliers",
        res.n_iter,
        res.objective,
        res.cuboids.len(),
        res.assignment.n_outliers()
    ));
    lap("lloyd", &mut timings);

    let mut res = context.estimate_number_of_boxes(res, &mut history, &mut log);
    for (k, c) in res.cuboids.iter_mut().enumerate() {
        c.label = Some(k);
    }
    log.push(format!(
        "final: {} boxes, {} outliers, J = {:.0}",
        res.cuboids.len(),
        res.assignment.n_outliers(),
        res.objective
    ));
    lap("number_of_boxes", &mut timings);

    SegmentationResult {
        cuboids: res.cuboids,
        labels: res.assignment.labels,
        faces: res.assignment.faces,
        objective: res.objective,
        sigma,
        spacing,
        normals: normals.to_vec(),
        patches,
        patch_labels,
        initial_cuboids: initial,
        history,
        log,
        timings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_are_24_symmetries() {
        assert_eq!(SYMMETRIES.len(), 24);
    }
}
