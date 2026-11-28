//! Command-line front end:
//!
//! ```text
//! cuboid_seg <points.npy|.xyz|.csv|.txt> [options]
//!
//!   --params FILE    JSON with SegmentationParams fields (missing = default),
//!                    e.g. {"box_penalty": 12250}
//!   --out FILE       write the result as JSON (default: print a summary only)
//!   --no-history     leave the Lloyd snapshots out of the JSON (smaller, faster)
//!   --no-normals     leave the per-point normals out of the JSON
//!   --threads N      number of worker threads (default: all cores)
//!   --quiet          do not print the log
//! ```

use cuboid_seg::io::{read_params, read_points, result_to_json};
use cuboid_seg::pipeline::{SegmentationParams, segment_cuboids_with};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct Args {
    input: PathBuf,
    params: Option<PathBuf>,
    out: Option<PathBuf>,
    history: bool,
    normals: bool,
    threads: Option<usize>,
    quiet: bool,
}

const USAGE: &str = "usage: cuboid_seg <points.npy|.xyz|.csv|.txt> [--params FILE] [--out FILE] \
[--no-history] [--no-normals] [--threads N] [--quiet]";

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut input = None;
    let mut args = Args {
        input: PathBuf::new(),
        params: None,
        out: None,
        history: true,
        normals: true,
        threads: None,
        quiet: false,
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--params" => args.params = Some(it.next().ok_or("--params needs a file")?.into()),
            "--out" => args.out = Some(it.next().ok_or("--out needs a file")?.into()),
            "--no-history" => args.history = false,
            "--no-normals" => args.normals = false,
            "--quiet" => args.quiet = true,
            "--threads" => {
                let n = it.next().ok_or("--threads needs a number")?;
                args.threads = Some(n.parse().map_err(|_| format!("bad thread count {n:?}"))?);
            }
            "-h" | "--help" => return Err(USAGE.into()),
            other if other.starts_with("--") => {
                return Err(format!("unknown option {other}\n{USAGE}"));
            }
            other => input = Some(PathBuf::from(other)),
        }
    }
    args.input = input.ok_or(USAGE)?;
    Ok(args)
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build_global()
            .map_err(|e| e.to_string())?;
    }
    let params = match &args.params {
        Some(p) => read_params(p)?,
        None => SegmentationParams::default(),
    };
    params
        .validate()
        .map_err(|e| format!("invalid parameters: {e}"))?;
    let points = read_points(&args.input)?;
    if points.len() < params.knn_k.max(3) {
        return Err(format!(
            "need at least {} points, got {}",
            params.knn_k.max(3),
            points.len()
        ));
    }

    let start = Instant::now();
    let result = segment_cuboids_with(&points, &params, args.history);
    let total = start.elapsed().as_secs_f64();

    if !args.quiet {
        for line in &result.log {
            eprintln!("{line}");
        }
        for (k, c) in result.cuboids.iter().enumerate() {
            eprintln!("box {k}: {c}, {} points", result.points_of(k).len());
        }
        eprintln!(
            "time: {total:.3} s on {} threads",
            rayon::current_num_threads()
        );
    }
    if let Some(out) = &args.out {
        let value = result_to_json(
            &result,
            &params,
            args.history,
            args.normals,
            points.len(),
            total,
        );
        let text = serde_json::to_string(&value).map_err(|e| e.to_string())?;
        std::fs::write(out, text).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
