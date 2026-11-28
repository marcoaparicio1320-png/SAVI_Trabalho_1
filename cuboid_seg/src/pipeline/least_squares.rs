//! Nonlinear least squares: a port of SciPy's `least_squares(method="trf")` for
//! problems WITHOUT bounds (`scipy/optimize/_lsq/trf.py::trf_no_bounds`), with
//! `x_scale="jac"`, `tr_solver="exact"`, no loss function (robust losses are
//! applied inside the residuals) and a 2-point finite-difference Jacobian.
//!
//! Minimises  F(x) = 1/2 ||f(x)||^2.  Each iteration, in the variables scaled by
//! the Jacobian column norms (x = d * x_h), solves the trust-region subproblem
//! ```text
//!     min_p  1/2 ||J_h p + f||^2   subject to  ||p|| <= Delta
//! ```
//! exactly through the SVD of J_h (Gauss-Newton step if it fits, otherwise the
//! Levenberg-Marquardt parameter alpha is found by Newton iterations on
//! ||p(alpha)|| = Delta), then updates Delta from the ratio of actual to
//! predicted reduction.
//!
//! As in SciPy, `max_nfev` counts residual evaluations at trial points (the
//! evaluations used for the finite-difference Jacobian are not counted).

use nalgebra::{DMatrix, DVector, SVD};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct LeastSquaresOptions {
    pub max_nfev: usize,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
}

impl Default for LeastSquaresOptions {
    fn default() -> Self {
        Self {
            max_nfev: 100,
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LeastSquaresResult {
    pub x: DVector<f64>,
    pub cost: f64,
    pub nfev: usize,
    pub njev: usize,
    /// SciPy's status: 0 max_nfev, 1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol,
    /// -1 residuals not finite at the initial point.
    pub status: i32,
}

/// 2-point forward differences, like `scipy.optimize._numdiff.approx_derivative`.
fn jacobian<F>(fun: &F, x: &DVector<f64>, f0: &DVector<f64>) -> DMatrix<f64>
where
    F: Fn(&DVector<f64>) -> DVector<f64> + Sync,
{
    let n = x.len();
    let m = f0.len();
    let rel_step = f64::EPSILON.sqrt();
    let columns: Vec<DVector<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let sign = if x[i] >= 0.0 { 1.0 } else { -1.0 };
            let mut h = rel_step * sign * x[i].abs().max(1.0);
            let mut xh = x.clone();
            xh[i] = x[i] + h;
            let dx = xh[i] - x[i];
            if dx == 0.0 {
                h = rel_step * sign * x[i].abs().max(1.0);
                xh[i] = x[i] + h;
            }
            let dx = xh[i] - x[i];
            (fun(&xh) - f0) / dx
        })
        .collect();
    let mut j = DMatrix::zeros(m, n);
    for (i, c) in columns.into_iter().enumerate() {
        j.set_column(i, &c);
    }
    j
}

/// Column norms of J, kept non-decreasing across iterations (SciPy's compute_jac_scale).
fn jac_scale(
    j: &DMatrix<f64>,
    scale_inv_old: Option<&DVector<f64>>,
) -> (DVector<f64>, DVector<f64>) {
    let mut scale_inv = DVector::from_iterator(j.ncols(), j.column_iter().map(|c| c.norm()));
    match scale_inv_old {
        None => scale_inv.iter_mut().for_each(|v| {
            if *v == 0.0 {
                *v = 1.0
            }
        }),
        Some(old) => scale_inv = scale_inv.sup(old),
    }
    (scale_inv.map(|v| 1.0 / v), scale_inv)
}

/// SciPy's solve_lsq_trust_region: returns (step, alpha).
fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &DVector<f64>,
    s: &DVector<f64>,
    v: &DMatrix<f64>,
    delta: f64,
    initial_alpha: Option<f64>,
) -> (DVector<f64>, f64) {
    let rtol = 0.01;
    let max_iter = 10;
    let suf = s.component_mul(uf);

    let phi_and_derivative = |alpha: f64| -> (f64, f64) {
        let denom = s.map(|v| v * v + alpha);
        let ratio = suf.component_div(&denom);
        let p_norm = ratio.norm().max(f64::MIN_POSITIVE);
        let phi = p_norm - delta;
        let phi_prime = -suf
            .iter()
            .zip(denom.iter())
            .map(|(sf, d)| sf * sf / (d * d * d))
            .sum::<f64>()
            / p_norm;
        (phi, phi_prime)
    };

    // Check if J has full rank and try the Gauss-Newton step.
    let full_rank = if m >= n && !s.is_empty() {
        let threshold = f64::EPSILON * m as f64 * s[0];
        s[s.len() - 1] > threshold
    } else {
        false
    };
    if full_rank {
        let p = -(v * uf.component_div(s));
        if p.norm() <= delta {
            return (p, 0.0);
        }
    }

    let mut alpha_upper = suf.norm() / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0);
        -phi / phi_prime
    } else {
        0.0
    };

    let mut alpha = match initial_alpha {
        None => (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt()),
        Some(a) if !full_rank && a == 0.0 => {
            (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
        }
        Some(a) => a,
    };

    for _ in 0..max_iter {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < rtol * delta {
            break;
        }
    }

    let denom = s.map(|v| v * v + alpha);
    let mut p = -(v * suf.component_div(&denom));
    // Make the norm of p equal to Delta (p is changed only slightly).
    let norm = p.norm();
    if norm > 0.0 {
        p *= delta / norm;
    }
    (p, alpha)
}

fn update_tr_radius(
    delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == actual_reduction && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };
    let delta = if ratio < 0.25 {
        0.25 * step_norm
    } else if ratio > 0.75 && bound_hit {
        delta * 2.0
    } else {
        delta
    };
    (delta, ratio)
}

fn check_termination(
    d_f: f64,
    f: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_satisfied = d_f < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        _ => None,
    }
}

/// Minimise 1/2 ||fun(x)||^2 from x0 (see the module docstring).
pub fn least_squares_trf<F>(
    fun: F,
    x0: DVector<f64>,
    options: LeastSquaresOptions,
) -> LeastSquaresResult
where
    F: Fn(&DVector<f64>) -> DVector<f64> + Sync,
{
    let mut x = x0;
    let mut f = fun(&x);
    if !f.iter().all(|v| v.is_finite()) {
        let cost = 0.5 * f.norm_squared();
        return LeastSquaresResult {
            x,
            cost,
            nfev: 1,
            njev: 0,
            status: -1,
        };
    }
    let mut nfev = 1usize;
    let mut j = jacobian(&fun, &x, &f);
    let mut njev = 1usize;
    let m = j.nrows();
    let n = j.ncols();
    let mut cost = 0.5 * f.norm_squared();
    let mut g = j.tr_mul(&f);
    let (mut scale, mut scale_inv) = jac_scale(&j, None);
    let mut delta = x.component_mul(&scale_inv).norm();
    if delta == 0.0 {
        delta = 1.0;
    }
    let max_nfev = options.max_nfev.max(1);
    let mut alpha = 0.0f64;
    let mut status: Option<i32> = None;

    loop {
        let g_norm = g.amax();
        if g_norm < options.gtol {
            status = Some(1);
        }
        if status.is_some() || nfev == max_nfev {
            break;
        }

        let d = scale.clone();
        let g_h = d.component_mul(&g);
        let mut j_h = j.clone();
        for (c, mut col) in j_h.column_iter_mut().enumerate() {
            col *= d[c];
        }
        // SVD of J_h through a QR factorisation (J_h is tall: m >> n).
        let (s, v, uf) = if m >= n {
            let qr = j_h.clone().qr();
            let r = qr.r();
            let mut qtf = f.clone();
            qr.q_tr_mul(&mut qtf);
            let qtf = qtf.rows(0, n).into_owned();
            let svd = SVD::new(r, true, true);
            let u_r = svd.u.unwrap();
            (
                svd.singular_values,
                svd.v_t.unwrap().transpose(),
                u_r.tr_mul(&qtf),
            )
        } else {
            let svd = SVD::new(j_h.clone(), true, true);
            let u = svd.u.unwrap();
            let uf = u.tr_mul(&f);
            (svd.singular_values, svd.v_t.unwrap().transpose(), uf)
        };

        let mut actual_reduction = -1.0f64;
        let mut x_new = x.clone();
        let mut f_new = f.clone();
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (step_h, new_alpha) = solve_lsq_trust_region(n, m, &uf, &s, &v, delta, Some(alpha));
            alpha = new_alpha;
            let j_step = &j_h * &step_h;
            let predicted_reduction = -(0.5 * j_step.norm_squared() + g_h.dot(&step_h));
            let step = d.component_mul(&step_h);
            x_new = &x + &step;
            f_new = fun(&x_new);
            nfev += 1;
            let step_h_norm = step_h.norm();
            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = 0.5 * f_new.norm_squared();
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = step.norm();
            status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                x.norm(),
                ratio,
                options.ftol,
                options.xtol,
            );
            if status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0 {
            x = x_new;
            f = f_new;
            cost = cost_new;
            j = jacobian(&fun, &x, &f);
            njev += 1;
            g = j.tr_mul(&f);
            let (sc, sc_inv) = jac_scale(&j, Some(&scale_inv));
            scale = sc;
            scale_inv = sc_inv;
        }
    }

    LeastSquaresResult {
        x,
        cost,
        nfev,
        njev,
        status: status.unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosenbrock() {
        let fun =
            |x: &DVector<f64>| DVector::from_vec(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]);
        let res = least_squares_trf(
            fun,
            DVector::from_vec(vec![-1.2, 1.0]),
            LeastSquaresOptions {
                max_nfev: 200,
                ftol: 1e-12,
                xtol: 1e-12,
                gtol: 1e-12,
            },
        );
        assert!(
            (res.x[0] - 1.0).abs() < 1e-6 && (res.x[1] - 1.0).abs() < 1e-6,
            "{:?}",
            res
        );
    }
}
