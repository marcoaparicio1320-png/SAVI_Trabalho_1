//! Small order statistics shared by the whole crate.
//!
//! They reproduce NumPy's defaults (`np.median`, `np.percentile` with the
//! "linear" method) so the Rust port sees the same robust extents as the Python
//! version.

/// Median (mean of the two middle values for an even length), like `np.median`.
/// Reorders `array`.
pub fn median(array: &mut [f64]) -> f64 {
    assert!(!array.is_empty(), "Cannot calculate median of empty slice");

    let length = array.len();
    let mid = length / 2;
    let (lower, median, _) = array.select_nth_unstable_by(mid, f64::total_cmp);

    if length % 2 == 0 {
        let left_mid = lower.iter().copied().max_by(f64::total_cmp).unwrap();
        left_mid.midpoint(*median)
    } else {
        *median
    }
}

/// Quantile in [0, 1] with linear interpolation between order statistics,
/// like `np.quantile(array, quantile)`. Reorders `array`.
pub fn quantile_linear(array: &mut [f64], quantile: f64) -> f64 {
    let size = array.len();
    assert!(size > 0, "Cannot calculate a quantile of an empty slice");
    if size == 1 {
        return array[0];
    }

    let pos = quantile.clamp(0.0, 1.0) * (size as f64 - 1.0);
    let low_index = pos.floor() as usize;
    let high_index = pos.ceil() as usize;

    let (_, low_val, higher) = array.select_nth_unstable_by(low_index, f64::total_cmp);
    let low_val = *low_val;

    if low_index == high_index {
        return low_val;
    }
    let high_val = higher.iter().copied().min_by(f64::total_cmp).unwrap();

    let t = pos - (low_index as f64);
    // NumPy's _lerp: a + (b - a) t, computed from the closer end for t >= 0.5.
    let diff = high_val - low_val;
    if t >= 0.5 {
        high_val - diff * (1.0 - t)
    } else {
        low_val + diff * t
    }
}

/// Percentile in [0, 100], like `np.percentile(array, pct)`. Reorders `array`.
pub fn percentile(array: &mut [f64], pct: f64) -> f64 {
    quantile_linear(array, pct / 100.0)
}

/// Percentile of the values produced by an iterator (collected into a buffer).
pub fn percentile_of(values: impl Iterator<Item = f64>, pct: f64) -> f64 {
    let mut buffer: Vec<f64> = values.collect();
    percentile(&mut buffer, pct)
}

/// `n_out` evenly spread indices out of `n`, like
/// `np.linspace(0, n - 1, n_out).round().astype(int)` (NumPy rounds half to even).
pub fn even_subsample(n: usize, n_out: usize) -> Vec<usize> {
    if n_out == 0 {
        return Vec::new();
    }
    if n_out == 1 {
        return vec![0];
    }
    let step = (n - 1) as f64 / (n_out - 1) as f64;
    (0..n_out)
        .map(|i| {
            if i == n_out - 1 {
                n - 1
            } else {
                (i as f64 * step).round_ties_even() as usize
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        let mut a = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        assert_eq!(median(&mut a.clone()), 3.5);
        // np.percentile([3,1,4,1,5,9,2,6], 99.5) = 8.895
        assert!((percentile(&mut a, 99.5) - 8.895).abs() < 1e-12);
        assert_eq!(even_subsample(5, 3), vec![0, 2, 4]);
        // np.linspace(0, 9, 4).round() = [0, 3, 6, 9]
        assert_eq!(even_subsample(10, 4), vec![0, 3, 6, 9]);
    }
}
