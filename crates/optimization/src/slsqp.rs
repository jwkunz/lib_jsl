//! SLSQP: sequential least-squares quadratic programming (Kraft, 1988; SciPy's
//! `minimize(method='SLSQP')`) for smooth problems with bounds and nonlinear equality and
//! inequality constraints.
//!
//! Each iteration minimises a quadratic model `½ dᵀBd + ∇fᵀd` of the objective subject to the
//! linearised constraints and the bounds (`B` is a positive definite BFGS approximation of the
//! Hessian of the Lagrangian, updated by Powell's damped formula), steps along `d` by a line search
//! on an ℓ₁ merit function whose penalty weights follow the multipliers of the subproblem, and stops
//! when the objective and the constraints settle to `ftol`. A subproblem whose linearised constraints
//! are inconsistent is relaxed by a scalar that scales their constants.
//!
//! See the book entry [Constrained optimisation](https://jwkunz.github.io/lib_jsl/book/optimization/constrained.html#slsqp).

use crate::constrained::{ConstrainedProblem, bound_constrained_qp, solve_dense};
use lib_jsl_core::ErrorsJSL;

type V = Vec<f64>;
type M = Vec<Vec<f64>>;

/// Options for [`slsqp`], with SciPy's defaults.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SlsqpOptions {
    /// The tolerance on the objective's change and on the constraint violation (SciPy's `ftol`).
    pub ftol: f64,
    /// The largest number of iterations (SciPy's `maxiter`).
    pub max_iterations: usize,
}

impl Default for SlsqpOptions {
    fn default() -> Self {
        SlsqpOptions { ftol: 1e-6, max_iterations: 100 }
    }
}

impl SlsqpOptions {
    pub fn new(ftol: f64, max_iterations: usize) -> Self {
        SlsqpOptions { ftol, max_iterations }
    }
}

/// Why [`slsqp`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SlsqpStatus {
    /// The objective and the constraints settled to `ftol`.
    Converged,
    /// The subproblem has no solution even with the constraints relaxed (SciPy's mode 4).
    InconsistentConstraints,
    /// The search direction is not a descent direction of the merit function, after a restart from
    /// the identity matrix (SciPy's mode 8).
    PositiveDirectionalDerivative,
    /// No acceptable step in ten tries of the line search, after a restart.
    LineSearchFailed,
    /// The iteration limit was reached (SciPy's mode 9).
    IterationLimit,
    /// The objective or a constraint was not finite.
    NotFinite,
}

/// The result of [`slsqp`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SlsqpResult {
    pub x: Vec<f64>,
    pub fun: f64,
    /// The gradient of the objective at `x`.
    pub jac: Vec<f64>,
    /// Multipliers of the equalities and (≥ 0) of the inequalities `g(x) ≤ 0`, from the last subproblem.
    pub equality_multipliers: Vec<f64>,
    pub inequality_multipliers: Vec<f64>,
    /// The largest constraint violation (bounds are always respected).
    pub maxcv: f64,
    /// Evaluations of the objective and constraints, of their derivatives, and iterations.
    pub nfev: usize,
    pub njev: usize,
    pub nit: usize,
    pub success: bool,
    pub status: SlsqpStatus,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solves `min ½ zᵀBz + gᵀz` subject to `a·z + c = 0` for the rows `eq` and `a·z + c ≥ 0` for the rows
/// `ineq`, through its dual (a QP in the multipliers with bounds). Returns `z` and the multipliers.
fn qp(b: &M, g: &[f64], eq: &[(V, f64)], ineq: &[(V, f64)]) -> Option<(V, V, V)> {
    let n = g.len();
    let rows: Vec<&(V, f64)> = eq.iter().chain(ineq).collect();
    let m = rows.len();
    let solve_b = |v: &[f64]| solve_dense(b.clone(), v.to_vec());
    let binv_g = solve_b(g)?;
    let binv_a: Vec<V> = rows.iter().map(|r| solve_b(&r.0)).collect::<Option<_>>()?;
    // Dual: min ½ yᵀ(A B⁻¹ Aᵀ)y + (c − A B⁻¹ g)ᵀy with y ≥ 0 on the inequalities; z = B⁻¹(Aᵀy − g).
    let mm: M = (0..m).map(|i| (0..m).map(|j| dot(&rows[i].0, &binv_a[j])).collect()).collect();
    let qq: V = (0..m).map(|i| rows[i].1 - dot(&rows[i].0, &binv_g)).collect();
    let y = if m == 0 { Vec::new() } else { bound_constrained_qp(&mm, &qq, eq.len())? };
    let z: V = (0..n).map(|k| -binv_g[k] + (0..m).map(|i| y[i] * binv_a[i][k]).sum::<f64>()).collect();
    if z.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // A solution of the dual that does not satisfy the constraints means the primal is infeasible.
    let scale = 1.0 + rows.iter().map(|r| r.1.abs()).fold(0.0f64, f64::max);
    let ok = rows.iter().enumerate().all(|(i, r)| {
        let v = dot(&r.0, &z) + r.1;
        if i < eq.len() { v.abs() <= 1e-7 * scale } else { v >= -1e-7 * scale }
    });
    if !ok {
        return None;
    }
    Some((z, y[..eq.len()].to_vec(), y[eq.len()..].to_vec()))
}

// ANCHOR: slsqp
/// Minimises `problem.objective` subject to the bounds `lower ≤ x ≤ upper` (`None`: unbounded) and the
/// problem's `inequalities(x) ≤ 0` and `equalities(x) = 0`, by SLSQP (SciPy's `minimize(method='SLSQP')`).
/// The problem's `gradient` and Jacobians are used (central differences unless the problem provides them);
/// `x0` is moved into the bounds first.
pub fn slsqp<P: ConstrainedProblem>(problem: &P, x0: Vec<f64>, lower: Option<&[f64]>, upper: Option<&[f64]>, options: SlsqpOptions) -> Result<SlsqpResult, ErrorsJSL> {
    let n = x0.len();
    if n == 0 {
        return Err(ErrorsJSL::Misconfiguration("Initial parameters must be a non-empty vector."));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(ErrorsJSL::InvalidInputRange("the initial point must be finite"));
    }
    let xl: V = lower.map_or(vec![f64::NEG_INFINITY; n], |l| l.iter().map(|v| if v.is_nan() { f64::NEG_INFINITY } else { *v }).collect());
    let xu: V = upper.map_or(vec![f64::INFINITY; n], |u| u.iter().map(|v| if v.is_nan() { f64::INFINITY } else { *v }).collect());
    if xl.len() != n || xu.len() != n {
        return Err(ErrorsJSL::IncompatibleArraySizes((xl.len().min(xu.len()), n)));
    }
    if (0..n).any(|i| xl[i] > xu[i]) {
        return Err(ErrorsJSL::InvalidInputRange("a lower bound exceeds its upper bound"));
    }
    if options.ftol.is_nan() || options.ftol < 0.0 || options.max_iterations == 0 {
        return Err(ErrorsJSL::InvalidInputRange("need ftol ≥ 0 and at least one iteration"));
    }
    let acc = options.ftol;
    let mut x: V = (0..n).map(|i| x0[i].max(xl[i]).min(xu[i])).collect();
    // The constraints as c(x) ≥ 0 after the equalities: c = [h; −g], with the rows of their Jacobians.
    let constraints = |x: &[f64]| -> (V, usize) {
        let (h, g) = (problem.equalities(x), problem.inequalities(x));
        let me = h.len();
        (h.into_iter().chain(g.into_iter().map(|v| -v)).collect(), me)
    };
    let jacobian = |x: &[f64]| -> M {
        let (je, ji) = (problem.equality_jacobian(x), problem.inequality_jacobian(x));
        je.into_iter().chain(ji.into_iter().map(|r| r.into_iter().map(|v| -v).collect())).collect()
    };
    let violation = |c: &[f64], me: usize| -> f64 { c.iter().enumerate().map(|(j, v)| if j < me { v.abs() } else { (-v).max(0.0) }).sum() };
    let (mut nfev, mut njev) = (0usize, 0usize);
    let mut f = problem.objective(&x);
    let (mut c, me) = constraints(&x);
    nfev += 1;
    if !f.is_finite() || c.iter().any(|v| !v.is_finite()) {
        return Err(ErrorsJSL::InvalidInputRange("the objective and constraints must be finite at the initial point"));
    }
    let m = c.len();
    let mut g = problem.gradient(&x);
    let mut a = jacobian(&x);
    njev += 1;
    let identity = || -> M { (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect() };
    let mut b = identity();
    let mut b_is_identity = true;
    let mut mu = vec![0.0; m];
    let (mut lam_eq, mut lam_in): (V, V) = (vec![0.0; me], vec![0.0; m - me]);
    let mut status = SlsqpStatus::IterationLimit;
    let mut nit = 0;
    'outer: while nit < options.max_iterations {
        nit += 1;
        // --- The subproblem: min ½ dᵀBd + gᵀd, A d + c (= 0 | ≥ 0), xl − x ≤ d ≤ xu − x.
        let bound_rows = |extra: usize| -> Vec<(V, f64)> {
            let mut out = Vec::new();
            for i in 0..n {
                if xl[i] > f64::NEG_INFINITY {
                    let mut r = vec![0.0; n + extra];
                    r[i] = 1.0;
                    out.push((r, x[i] - xl[i]));
                }
                if xu[i] < f64::INFINITY {
                    let mut r = vec![0.0; n + extra];
                    r[i] = -1.0;
                    out.push((r, xu[i] - x[i]));
                }
            }
            out
        };
        // `d + (x − xl) ≥ 0` is the same as `d ≥ xl − x`.
        let eq_rows: Vec<(V, f64)> = (0..me).map(|j| (a[j].clone(), c[j])).collect();
        let mut in_rows: Vec<(V, f64)> = (me..m).map(|j| (a[j].clone(), c[j])).collect();
        let n_general_in = in_rows.len();
        in_rows.extend(bound_rows(0));
        let mut relaxed = false;
        let sol = match qp(&b, &g, &eq_rows, &in_rows) {
            Some(s) => s,
            None => {
                // Inconsistent linearised constraints: scale their constants by δ ∈ [0, 1] and penalise 1 − δ.
                relaxed = true;
                let trace: f64 = (0..n).map(|i| b[i][i]).sum::<f64>() / n as f64;
                let rho = 1e4 * trace.max(1.0) * (1.0 + g.iter().fold(0.0f64, |s, v| s.max(v.abs())));
                let mut b_ext: M = b.iter().map(|r| r.iter().copied().chain(std::iter::once(0.0)).collect()).collect();
                b_ext.push(vec![0.0; n + 1]);
                b_ext[n][n] = rho;
                let g_ext: V = g.iter().copied().chain(std::iter::once(-rho)).collect();
                let eq_ext: Vec<(V, f64)> = (0..me).map(|j| (a[j].iter().copied().chain(std::iter::once(c[j])).collect(), 0.0)).collect();
                let mut in_ext: Vec<(V, f64)> = (me..m).map(|j| (a[j].iter().copied().chain(std::iter::once(c[j])).collect(), 0.0)).collect();
                in_ext.extend(bound_rows(1));
                let mut r0 = vec![0.0; n + 1];
                r0[n] = 1.0;
                in_ext.push((r0, 0.0));
                let mut r1 = vec![0.0; n + 1];
                r1[n] = -1.0;
                in_ext.push((r1, 1.0));
                match qp(&b_ext, &g_ext, &eq_ext, &in_ext) {
                    Some((mut z, le, li)) => {
                        z.truncate(n);
                        (z, le, li)
                    }
                    None => {
                        if !b_is_identity {
                            b = identity();
                            b_is_identity = true;
                            continue 'outer;
                        }
                        status = SlsqpStatus::InconsistentConstraints;
                        break 'outer;
                    }
                }
            }
        };
        let (d, le, li) = sol;
        lam_eq = le;
        lam_in = li[..n_general_in].to_vec();
        let lam: V = lam_eq.iter().chain(&lam_in).copied().collect();
        // --- Convergence of the model: a negligible predicted decrease at a feasible point.
        let gd = dot(&g, &d);
        let viol0 = violation(&c, me);
        if !relaxed && gd.abs() < acc && viol0 < acc {
            status = SlsqpStatus::Converged;
            break;
        }
        // --- The merit function f + Σ μ_j |violation_j| and its directional derivative along d.
        for j in 0..m {
            mu[j] = lam[j].abs().max(0.5 * (mu[j] + lam[j].abs()));
        }
        let merit = |f: f64, c: &[f64]| -> f64 { f + c.iter().enumerate().map(|(j, v)| mu[j] * if j < me { v.abs() } else { (-v).max(0.0) }).sum::<f64>() };
        let t0 = merit(f, &c);
        let dphi = gd - c.iter().enumerate().map(|(j, v)| mu[j] * if j < me { v.abs() } else { (-v).max(0.0) }).sum::<f64>();
        if dphi >= 0.0 {
            if !b_is_identity {
                b = identity();
                b_is_identity = true;
                continue;
            }
            status = SlsqpStatus::PositiveDirectionalDerivative;
            break;
        }
        // --- The line search: Armijo with safeguarded quadratic interpolation.
        let mut alpha: f64 = 1.0;
        let mut accepted = None;
        for _ in 0..10 {
            let xn: V = (0..n).map(|i| (x[i] + alpha * d[i]).max(xl[i]).min(xu[i])).collect();
            let fn_ = problem.objective(&xn);
            let (cn, _) = constraints(&xn);
            nfev += 1;
            if !fn_.is_finite() || cn.iter().any(|v| !v.is_finite()) {
                alpha *= 0.5;
                continue;
            }
            let t = merit(fn_, &cn);
            if t - t0 <= 0.1 * alpha * dphi {
                accepted = Some((xn, fn_, cn));
                break;
            }
            let interp = -dphi * alpha * alpha / (2.0 * (t - t0 - dphi * alpha));
            alpha = interp.max(0.1 * alpha).min(0.5 * alpha);
        }
        let Some((xn, fn_, cn)) = accepted else {
            if !b_is_identity {
                b = identity();
                b_is_identity = true;
                continue;
            }
            status = SlsqpStatus::LineSearchFailed;
            break;
        };
        // --- The damped BFGS update of B with the change of the Lagrangian's gradient.
        let g_new = problem.gradient(&xn);
        let a_new = jacobian(&xn);
        njev += 1;
        let s: V = (0..n).map(|i| xn[i] - x[i]).collect();
        let grad_l = |gr: &[f64], ar: &M| -> V { (0..n).map(|k| gr[k] - (0..m).map(|j| lam[j] * ar[j][k]).sum::<f64>()).collect() };
        let gl_new = grad_l(&g_new, &a_new);
        let gl_old = grad_l(&g, &a);
        let mut y: V = (0..n).map(|k| gl_new[k] - gl_old[k]).collect();
        let bs: V = b.iter().map(|r| dot(r, &s)).collect();
        let sbs = dot(&s, &bs);
        if sbs > 1e-300 {
            let mut sy = dot(&s, &y);
            if sy < 0.2 * sbs {
                let theta = 0.8 * sbs / (sbs - sy);
                y = (0..n).map(|k| theta * y[k] + (1.0 - theta) * bs[k]).collect();
                sy = dot(&s, &y);
            }
            for i in 0..n {
                for j in 0..n {
                    b[i][j] += y[i] * y[j] / sy - bs[i] * bs[j] / sbs;
                }
            }
            b_is_identity = false;
        }
        // --- Convergence: the objective or the point barely moved and the constraints hold.
        let f_old = f;
        x = xn;
        f = fn_;
        c = cn;
        g = g_new;
        a = a_new;
        let step_norm = dot(&s, &s).sqrt();
        if ((f - f_old).abs() < acc || step_norm < acc) && violation(&c, me) < acc {
            status = SlsqpStatus::Converged;
            break;
        }
    }
    let (h_final, g_final) = (problem.equalities(&x), problem.inequalities(&x));
    let maxcv = h_final.iter().map(|v| v.abs()).chain(g_final.iter().map(|v| v.max(0.0))).fold(0.0, f64::max);
    Ok(SlsqpResult { jac: g, fun: f, maxcv, equality_multipliers: lam_eq, inequality_multipliers: lam_in, x, nfev, njev, nit, success: status == SlsqpStatus::Converged, status })
}
// ANCHOR_END: slsqp

#[cfg(test)]
mod tests {
    use super::*;

    struct Rosen;
    impl ConstrainedProblem for Rosen {
        fn objective(&self, x: &[f64]) -> f64 {
            100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2)
        }
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            vec![-400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] * x[0])]
        }
    }

    struct Disc;
    impl ConstrainedProblem for Disc {
        fn objective(&self, x: &[f64]) -> f64 {
            Rosen.objective(x)
        }
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            Rosen.gradient(x)
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x[0] * x[0] + x[1] * x[1] - 1.5]
        }
        fn inequality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![vec![2.0 * x[0], 2.0 * x[1]]]
        }
    }

    struct Tutorial;
    impl ConstrainedProblem for Tutorial {
        fn objective(&self, x: &[f64]) -> f64 {
            x[0] * x[1]
        }
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            vec![x[1], x[0]]
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x[0] * x[0] + x[1] * x[1] - 1.0, -x[1]]
        }
        fn inequality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![vec![2.0 * x[0], 2.0 * x[1]], vec![0.0, -1.0]]
        }
    }

    struct Hs071;
    impl ConstrainedProblem for Hs071 {
        fn objective(&self, x: &[f64]) -> f64 {
            x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
        }
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            vec![x[3] * (2.0 * x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * (x[0] + x[1] + x[2])]
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![25.0 - x[0] * x[1] * x[2] * x[3]]
        }
        fn inequality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![vec![-x[1] * x[2] * x[3], -x[0] * x[2] * x[3], -x[0] * x[1] * x[3], -x[0] * x[1] * x[2]]]
        }
        fn equalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x.iter().map(|v| v * v).sum::<f64>() - 40.0]
        }
        fn equality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![x.iter().map(|v| 2.0 * v).collect()]
        }
    }

    struct BoxProblem;
    impl ConstrainedProblem for BoxProblem {
        fn objective(&self, x: &[f64]) -> f64 {
            -x[0] * x[1] * x[2]
        }
        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            vec![-x[1] * x[2], -x[0] * x[2], -x[0] * x[1]]
        }
        fn equalities(&self, x: &[f64]) -> Vec<f64> {
            vec![2.0 * (x[0] * x[1] + x[1] * x[2] + x[0] * x[2]) - 6.0]
        }
        fn equality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![vec![2.0 * (x[1] + x[2]), 2.0 * (x[0] + x[2]), 2.0 * (x[0] + x[1])]]
        }
    }

    struct Inconsistent;
    impl ConstrainedProblem for Inconsistent {
        // min x + y inside the unit disc and outside the disc of radius ½: from the origin the second
        // constraint's linearisation (−¼ ≥ 0) cannot hold.
        fn objective(&self, x: &[f64]) -> f64 {
            x[0] + x[1]
        }
        fn gradient(&self, _x: &[f64]) -> Vec<f64> {
            vec![1.0, 1.0]
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x[0] * x[0] + x[1] * x[1] - 1.0, 0.25 - x[0] * x[0] - x[1] * x[1]]
        }
        fn inequality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
            vec![vec![2.0 * x[0], 2.0 * x[1]], vec![-2.0 * x[0], -2.0 * x[1]]]
        }
    }

    // SciPy 1.17's SLSQP with analytic derivatives takes 34 iterations (47 evaluations) on Rosenbrock, 27 (38)
    // in the disc, 6 (7) on the tutorial from (−½, 1), 5 (5) on HS071, 11 (15) on the box of surface area 6 and
    // 25 (35) on Rosenbrock with bounds: the library's counts are the same or within three.
    #[test]
    fn follows_scipys_slsqp_iteration_for_iteration() {
        let o = SlsqpOptions::default();
        let r = slsqp(&Rosen, vec![-1.2, 1.0], None, None, o).unwrap();
        assert!(r.success && (r.x[0] - 0.999922).abs() < 1e-5 && (r.x[1] - 0.999851).abs() < 1e-5 && r.nit == 34 && r.nfev == 47, "{r:?}");
        let r = slsqp(&Disc, vec![-1.0, 0.0], None, None, o).unwrap();
        assert!(r.success && (r.x[0] - 0.907234).abs() < 1e-5 && (r.x[1] - 0.822755).abs() < 1e-5 && r.nit.abs_diff(27) <= 3 && r.maxcv < 1e-8, "{r:?}");
        // From (1, 1) both methods stop at (0, 0), a stationary point of the problem.
        let r = slsqp(&Tutorial, vec![1.0, 1.0], None, None, o).unwrap();
        assert!(r.success && r.x[0].abs() < 1e-6 && r.x[1].abs() < 1e-6 && r.nit == 2, "{r:?}");
        let r = slsqp(&Tutorial, vec![-0.5, 1.0], None, None, o).unwrap();
        let s = 0.5f64.sqrt();
        assert!(r.success && (r.x[0] + s).abs() < 1e-4 && (r.x[1] - s).abs() < 1e-4 && r.nit.abs_diff(6) <= 1, "{r:?}");
        let r = slsqp(&Hs071, vec![1.0, 5.0, 5.0, 1.0], Some(&[1.0; 4]), Some(&[5.0; 4]), o).unwrap();
        assert!(r.success && (r.fun - 17.014017).abs() < 1e-5 && (r.x[1] - 4.742996).abs() < 1e-4 && r.nit == 5 && r.maxcv < 1e-6, "{r:?}");
        assert!(r.inequality_multipliers.len() == 1 && r.equality_multipliers.len() == 1);
        let r = slsqp(&BoxProblem, vec![0.5, 1.0, 2.0], None, None, o).unwrap();
        assert!(r.success && r.x.iter().all(|v| (v - 1.0).abs() < 1e-3) && r.nit.abs_diff(11) <= 1, "{r:?}");
        let r = slsqp(&Rosen, vec![-1.2, 1.0], Some(&[-2.0, -2.0]), Some(&[0.5, 2.0]), o).unwrap();
        assert!(r.success && r.x[0] == 0.5 && (r.x[1] - 0.250014).abs() < 1e-4 && r.nit == 25, "{r:?}");
    }

    #[test]
    fn a_relaxed_subproblem_handles_inconsistent_linearisations() {
        // SciPy: 6 iterations from the origin and 10 from (0.1, −0.05), both to (−0.7071, −0.7071).
        let o = SlsqpOptions::default();
        let r = slsqp(&Inconsistent, vec![0.0, 0.0], None, None, o).unwrap();
        assert!(r.success && (r.x[0] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-4 && (r.x[1] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-4 && r.nit.abs_diff(6) <= 1, "{r:?}");
        let r = slsqp(&Inconsistent, vec![0.1, -0.05], None, None, o).unwrap();
        assert!(r.success && (r.x[0] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5 && r.nit.abs_diff(10) <= 1, "{r:?}");
    }

    #[test]
    fn tolerances_limits_and_errors() {
        // A tighter ftol gives a more accurate point.
        let loose = slsqp(&Rosen, vec![-1.2, 1.0], None, None, SlsqpOptions::default()).unwrap();
        let tight = slsqp(&Rosen, vec![-1.2, 1.0], None, None, SlsqpOptions::new(1e-12, 200)).unwrap();
        assert!(tight.success && (tight.x[0] - 1.0).abs() < (loose.x[0] - 1.0).abs() && (tight.x[0] - 1.0).abs() < 1e-6, "{tight:?}");
        let r = slsqp(&Rosen, vec![-1.2, 1.0], None, None, SlsqpOptions::new(1e-6, 5)).unwrap();
        assert!(!r.success && r.status == SlsqpStatus::IterationLimit && r.nit == 5);
        // The start is moved into the bounds, and the result respects them.
        let r = slsqp(&Rosen, vec![5.0, 5.0], Some(&[-1.0, -1.0]), Some(&[1.0, 1.0]), SlsqpOptions::default()).unwrap();
        assert!(r.x.iter().all(|v| (-1.0..=1.0).contains(v)) && (r.x[0] - 1.0).abs() < 1e-3);
        assert!(slsqp(&Rosen, vec![], None, None, SlsqpOptions::default()).is_err());
        assert!(slsqp(&Rosen, vec![0.0, 0.0], Some(&[1.0, 0.0]), Some(&[0.0, 1.0]), SlsqpOptions::default()).is_err());
        assert!(slsqp(&Rosen, vec![0.0, 0.0], None, None, SlsqpOptions::new(-1.0, 10)).is_err());
        assert!(slsqp(&Rosen, vec![0.0, 0.0], Some(&[0.0]), None, SlsqpOptions::default()).is_err());
    }
}
