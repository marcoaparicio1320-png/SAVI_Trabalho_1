//! Input / output for the command-line tool.
//!
//! Input point clouds:
//!   * `.npy`  NumPy array of shape (N, 3), float64 or float32, C order
//!     (what `np.save` writes);
//!   * anything else: text, one point per line, 3 numbers separated by spaces,
//!     commas, semicolons or tabs (lines starting with `#` or that do not
//!     parse are skipped, e.g. a CSV header).
//!
//! Output: one JSON document with the segmentation (see `result_to_json`).
//! Point labels use -1 for "outlier / none", as in the Python package, and
//! matrices are written as lists of rows.

use crate::cuboid::Cuboid;
use crate::pipeline::{SegmentationParams, SegmentationResult};
use nalgebra::{Point3, Vector3};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

/// Read an (N, 3) point cloud from a `.npy` or text file.
pub fn read_points(path: &Path) -> Result<Vec<Point3<f64>>, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.starts_with(b"\x93NUMPY") {
        read_npy(&bytes)
    } else {
        read_text(&String::from_utf8_lossy(&bytes))
    }
}

fn read_npy(bytes: &[u8]) -> Result<Vec<Point3<f64>>, String> {
    if bytes.len() < 10 {
        return Err("truncated .npy file".into());
    }
    let major = bytes[6];
    let (header_len, offset) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        if bytes.len() < 12 {
            return Err("truncated .npy file".into());
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(
        bytes
            .get(offset..offset + header_len)
            .ok_or("truncated .npy header")?,
    )
    .map_err(|_| "invalid .npy header")?;
    let data = &bytes[offset + header_len..];

    let field = |name: &str| -> Option<&str> {
        let key = format!("'{name}':");
        let start = header.find(&key)? + key.len();
        Some(header[start..].trim_start())
    };
    let descr = field("descr").ok_or("no descr in .npy header")?;
    let descr = descr
        .trim_start_matches('\'')
        .split('\'')
        .next()
        .unwrap_or("");
    if field("fortran_order").is_some_and(|f| f.starts_with("True")) {
        return Err(
            "Fortran-ordered .npy arrays are not supported (use np.ascontiguousarray)".into(),
        );
    }
    let shape_text = field("shape").ok_or("no shape in .npy header")?;
    let shape_text = shape_text
        .trim_start_matches('(')
        .split(')')
        .next()
        .unwrap_or("");
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!("bad shape {shape_text:?}"))
        })
        .collect::<Result<_, _>>()?;
    if shape.len() != 2 || shape[1] != 3 {
        return Err(format!("expected an (N, 3) array, got shape {shape:?}"));
    }
    let n = shape[0];
    let values: Vec<f64> = match descr {
        "<f8" => data
            .chunks_exact(8)
            .take(3 * n)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        "<f4" => data
            .chunks_exact(4)
            .take(3 * n)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        other => {
            return Err(format!(
                "unsupported .npy dtype {other:?} (use float64 or float32)"
            ));
        }
    };
    if values.len() != 3 * n {
        return Err("truncated .npy data".into());
    }
    Ok(values
        .chunks_exact(3)
        .map(|c| Point3::new(c[0], c[1], c[2]))
        .collect())
}

fn read_text(text: &str) -> Result<Vec<Point3<f64>>, String> {
    let points: Vec<Point3<f64>> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|line| {
            let v: Vec<f64> = line
                .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
                .filter(|s| !s.is_empty())
                .take(3)
                .map(|s| s.parse::<f64>())
                .collect::<Result<_, _>>()
                .ok()?;
            (v.len() == 3).then(|| Point3::new(v[0], v[1], v[2]))
        })
        .collect();
    if points.is_empty() {
        return Err("no points found in the text file".into());
    }
    Ok(points)
}

/// Read SegmentationParams from a JSON object (missing fields = defaults).
pub fn read_params(path: &Path) -> Result<SegmentationParams, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("invalid parameters in {}: {e}", path.display()))
}

fn labels_json(labels: &[Option<usize>]) -> Value {
    Value::from(
        labels
            .iter()
            .map(|l| l.map_or(-1i64, |v| v as i64))
            .collect::<Vec<i64>>(),
    )
}

fn vec3(v: &Vector3<f64>) -> Value {
    json!([v[0], v[1], v[2]])
}

pub fn cuboid_json(c: &Cuboid) -> Value {
    let r = c.rotation.matrix();
    json!({
        "center": [c.center[0], c.center[1], c.center[2]],
        "rotation": [
            [r[(0, 0)], r[(0, 1)], r[(0, 2)]],
            [r[(1, 0)], r[(1, 1)], r[(1, 2)]],
            [r[(2, 0)], r[(2, 1)], r[(2, 2)]],
        ],
        "half_extents": vec3(&c.half_extensions),
        "label": c.label.map_or(Value::Null, |l| Value::from(l as i64)),
        "face_support": c.face_support.to_vec(),
    })
}

/// The whole result as JSON. `history` and `normals` can be left out to keep the file small.
pub fn result_to_json(
    result: &SegmentationResult,
    params: &SegmentationParams,
    include_history: bool,
    include_normals: bool,
    n_points: usize,
    total_seconds: f64,
) -> Value {
    let cuboids: Vec<Value> = result.cuboids.iter().map(cuboid_json).collect();
    let initial: Vec<Value> = result.initial_cuboids.iter().map(cuboid_json).collect();
    let patches: Vec<Value> = result
        .patches
        .iter()
        .map(|p| {
            json!({
                "indices": p.indices,
                "normal": vec3(&p.normal),
                "centroid": [p.centroid[0], p.centroid[1], p.centroid[2]],
                "rms": p.rms,
                "diameter": p.diameter,
            })
        })
        .collect();
    let history: Vec<Value> = if include_history {
        result
            .history
            .iter()
            .map(|s| {
                json!({
                    "stage": s.stage,
                    "iteration": s.iteration,
                    "cuboids": s.cuboids.iter().map(cuboid_json).collect::<Vec<_>>(),
                    "labels": labels_json(&s.labels),
                    "faces": labels_json(&s.faces),
                    "objective": s.objective,
                    "sigma_used": s.sigma_used,
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let normals: Value = if include_normals {
        Value::from(
            result
                .normals
                .iter()
                .map(|n| vec![n[0], n[1], n[2]])
                .collect::<Vec<_>>(),
        )
    } else {
        Value::Null
    };
    let timings: serde_json::Map<String, Value> = result
        .timings
        .iter()
        .map(|(k, v)| (k.clone(), Value::from(*v)))
        .collect();
    json!({
        "n_points": n_points,
        "cuboids": cuboids,
        "labels": labels_json(&result.labels),
        "faces": labels_json(&result.faces),
        "objective": result.objective,
        "sigma": result.sigma,
        "spacing": result.spacing,
        "normals": normals,
        "patches": patches,
        "patch_labels": labels_json(&result.patch_labels),
        "initial_cuboids": initial,
        "history": history,
        "log": result.log,
        "timings": timings,
        "total_seconds": total_seconds,
        "threads": rayon::current_num_threads(),
        "params": serde_json::to_value(params).unwrap_or(Value::Null),
    })
}
