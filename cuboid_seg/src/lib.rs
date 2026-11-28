//! # Cuboid Segmentation
//!
//! This is a full pipeline excluding visualization
//! and testing for segmenting cuboids in in cloud points.
//! It does not include colour in its segmentations
//!
//! ```text
//! use cuboid_seg::pipeline::{segment_cuboids, SegmentationParams};
//! let result = segment_cuboids(&points, &SegmentationParams::default());
//! result.cuboids   // Vec<Cuboid>: centre, rotation, half-extents of each box
//! result.labels    // Vec<Option<usize>>: box of each point, None = outlier
//! ```
//!
//! Modules, in pipeline order:
//! ```text
//!     pipeline::preprocessing   spacing, noise, PCA normals and curvature
//!     pipeline::patches         planar patches (region growing)
//!     pipeline::initialization  box candidates from patches + model selection
//!     pipeline::assignment      point -> (box, face) costs and assignment
//!     pipeline::optimization    9-DOF robust refit of one box (trust-region least squares)
//!     pipeline::lloyd           alternate assignment and refit (with annealing)
//!     pipeline                  segment_cuboids(): everything, plus adding/merging/removing boxes
//!     cuboid                    the Cuboid struct and finite-face distances
//!     io                        .npy / text point clouds and the JSON result
//! ```
//! Visualization, synthetic data and tests live in the Python package.

pub mod cuboid;
pub mod io;
pub mod pipeline;
pub mod stats;

#[cfg(feature = "python")]
pub mod python;
