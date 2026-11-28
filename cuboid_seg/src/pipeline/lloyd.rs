//! Generalised Lloyd iteration: alternate (assign points) <-> (refit boxes).
//!
//! Like k-means, but each cluster is a cuboid instead of a centroid:
//! ```text
//!     repeat
//!       1. ASSIGN   each point to its cheapest (cuboid, face), or outlier   (assignment.rs)
//!       2. DROP     cuboids that explain fewer than min_box_points points
//!       3. REFIT    every cuboid to its own points                          (optimization.rs)
//! ```
//! Annealing
//! ---
//! A rough initial box may be off by more than the noise, so its points would
//! all look like outliers. The first iterations therefore use an inflated noise
//! scale that decays geometrically to the true one:
//! ```text
//!     sigma_it = sigma * max(1, anneal_start * anneal_decay^it)     (3.0, 1.8, 1.08, 1, 1, ...)
//! ```
//! The objective J (assignment.rs) is always evaluated with the TRUE sigma, so
//! iterations are comparable, and the best solution seen is the one returned.
//!
//! Stopping (once sigma_it = sigma)
//! ---
//!   * fewer than label_change_tol of the points change box AND no parameter moved
//!     more than param_change_tol * sigma, or
//!   * J improved by less than stall_rel_tol for stall_patience iterations in a row
//!     (guards against small oscillations), or
//!   * max_iter iterations.

use super::SegmentationParams;
use super::assignment::{Assignment, assign_points, objective, set_face_support};
use super::optimization::optimize_cuboid;
use crate::cuboid::Cuboid;
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

/// Faces with fewer points than this count as unobserved in `face_support`.
pub const MIN_FACE_POINTS: usize = 10;

/// State at the START of an iteration: the cuboids and the assignment they produce.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub stage: String,
    pub iteration: usize,
    pub cuboids: Vec<Cuboid>,
    pub labels: Vec<Option<usize>>,
    pub faces: Vec<Option<usize>>,
    pub objective: f64,
    pub sigma_used: f64,
}

#[derive(Debug, Clone)]
pub struct LloydResult {
    pub cuboids: Vec<Cuboid>,
    pub assignment: Assignment,
    pub objective: f64,
    pub n_iter: usize,
    pub converged: bool,
    pub history: Vec<Snapshot>,
}

/// Largest movement between two boxes: centre shift, half-extent change, or
/// rotation angle times the largest half-extent (displacement of a corner).
fn param_change(old: &Cuboid, new: &Cuboid) -> f64 {
    let relative = old.rotation.matrix().transpose() * new.rotation.matrix();
    let angle = ((relative.trace() - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    let center = (old.center - new.center).abs().max();
    let extent = (old.half_extensions - new.half_extensions).abs().max();
    center.max(extent).max(angle * new.half_extensions.max())
}

/// Run the iteration from the given cuboids. `stage` only labels the history.
/// `keep_history = false` skips the per-iteration snapshots (saves memory).
pub fn generalized_lloyd(
    points: &[Point3<f64>],
    cuboids: &[Cuboid],
    normals: Option<&[Vector3<f64>]>,
    sigma: f64,
    spacing: f64,
    params: &SegmentationParams,
    stage: &str,
    keep_history: bool,
) -> LloydResult {
    let p = params;
    let assign = |cubs: &[Cuboid], s: f64| {
        assign_points(
            points,
            cubs,
            normals,
            s,
            p.normal_weight,
            p.outlier_cost(),
            MIN_FACE_POINTS,
        )
    };
    let mut current: Vec<Cuboid> = cuboids.to_vec();
    let mut history: Vec<Snapshot> = Vec::new();
    let mut best: Option<(f64, Vec<Cuboid>)> = None;
    let mut prev_labels: Option<Vec<Option<usize>>> = None;
    let mut converged = false;
    let mut iteration = 0usize;
    let mut stall = 0usize;
    let mut best_j = f64::INFINITY;
    let mut last_change = f64::INFINITY;

    for it in 0..p.max_iter {
        iteration = it;
        let s_it = sigma * (p.anneal_start * p.anneal_decay.powi(it as i32)).max(1.0);
        let mut asg = assign(&current, s_it);

        let counts = asg.counts(current.len());
        if !current.is_empty() && counts.iter().any(|&c| c < p.min_box_points) {
            current = current
                .into_iter()
                .zip(counts)
                .filter(|(_, c)| *c >= p.min_box_points)
                .map(|(cub, _)| cub)
                .collect();
            asg = assign(&current, s_it);
        }

        let j_value = if s_it == sigma {
            objective(&asg, current.len(), p.penalty_per_box())
        } else {
            objective(&assign(&current, sigma), current.len(), p.penalty_per_box())
        };
        if keep_history {
            history.push(Snapshot {
                stage: stage.to_string(),
                iteration: it,
                cuboids: current.clone(),
                labels: asg.labels.clone(),
                faces: asg.faces.clone(),
                objective: j_value,
                sigma_used: s_it,
            });
        }
        if s_it == sigma && best.as_ref().is_none_or(|(bj, _)| j_value < bj - 1e-9) {
            best = Some((j_value, current.clone()));
        }

        if current.is_empty() {
            break;
        }
        if s_it == sigma {
            if let Some(prev) = &prev_labels {
                let changed =
                    prev.iter().zip(&asg.labels).filter(|(a, b)| a != b).count() as f64
                        / points.len().max(1) as f64;
                if changed < p.label_change_tol && last_change < p.param_change_tol * sigma {
                    converged = true;
                    break;
                }
            }
            stall = if j_value < best_j * (1.0 - p.stall_rel_tol) {
                0
            } else {
                stall + 1
            };
            best_j = best_j.min(j_value);
            if stall >= p.stall_patience {
                converged = true;
                break;
            }
        }
        prev_labels = Some(asg.labels.clone());

        // REFIT every box to its own points (independent fits, in parallel).
        let new: Vec<Cuboid> = current
            .par_iter()
            .enumerate()
            .map(|(k, cub)| {
                let mut own_points = Vec::new();
                let mut own_faces = Vec::new();
                let mut own_normals = Vec::new();
                let mut other_points = Vec::new();
                for (i, label) in asg.labels.iter().enumerate() {
                    match label {
                        Some(l) if *l == k => {
                            own_points.push(points[i]);
                            own_faces.push(asg.faces[i].unwrap());
                            if let Some(nn) = normals {
                                own_normals.push(nn[i]);
                            }
                        }
                        Some(_) => other_points.push(points[i]),
                        None => {}
                    }
                }
                optimize_cuboid(
                    cub,
                    &own_points,
                    &own_faces,
                    s_it,
                    spacing,
                    normals.map(|_| own_normals.as_slice()),
                    Some(&other_points),
                    p,
                )
            })
            .collect();
        last_change = current
            .iter()
            .zip(&new)
            .map(|(o, n)| param_change(o, n))
            .fold(0.0, f64::max);
        current = new;
    }

    // best is None only if max_iter is tiny
    let mut final_cuboids = best.map(|(_, c)| c).unwrap_or(current);
    let asg = assign(&final_cuboids, sigma);
    set_face_support(&mut final_cuboids, &asg); // refreshes face_support
    let j_value = objective(&asg, final_cuboids.len(), p.penalty_per_box());
    LloydResult {
        cuboids: final_cuboids,
        assignment: asg,
        objective: j_value,
        n_iter: iteration + 1,
        converged,
        history,
    }
}
