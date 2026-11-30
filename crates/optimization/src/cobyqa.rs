//! COBYQA: constrained optimisation by quadratic approximations (Ragonneau, 2022; SciPy's
//! `minimize(method='COBYQA')`), a derivative-free trust-region method for problems with bounds and
//! nonlinear inequality and equality constraints.
//!
//! The objective and each constraint get a quadratic model that interpolates their values at
//! `2n + 1` points (more with [`CobyqaOptions::npt`]), the one of least Frobenius norm of the change
//! of its Hessian from the previous model. Each iteration takes a Byrd–Omojokun step from the best
//! point: a *normal* step that reduces the violation of the linearised constraints, and a
//! *tangential* step that reduces the model of the Lagrangian without undoing that, both within the
//! trust region and the bounds; the step is judged on an ℓ₂ merit function whose penalty parameter
//! rises with the Lagrange multiplier estimates. Steps that do not pay are followed by moves that
//! restore the geometry of the interpolation set, and the resolution `ρ` of the trust region falls
//! from `rhobeg` to `rhoend`.
//!
//! See the book entry [Constrained optimisation](https://jwkunz.github.io/lib_jsl/book/optimization/constrained.html#cobyqa).

#![allow(clippy::needless_range_loop)]

use crate::constrained::{ConstrainedProblem, bound_constrained_qp};
use lib_jsl_core::ErrorsJSL;
use lib_jsl_linalg::{Eigh, UPLO};
use ndarray::Array2;
use std::cell::RefCell;

const TINY: f64 = f64::MIN_POSITIVE;
const EPS: f64 = f64::EPSILON;
/// SciPy's `BARRIER`: function values are clipped to ±2¹⁰⁰ and NaN becomes +2¹⁰⁰.
const BARRIER: f64 = 1.267_650_600_228_229_4e30;

type V = Vec<f64>;
type M = Vec<Vec<f64>>;

// ---------------------------------------------------------------------------------------------
// Options and result
// ---------------------------------------------------------------------------------------------

/// Options for [`cobyqa`], with SciPy's defaults.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CobyqaOptions {
    /// The initial trust-region radius.
    pub rhobeg: f64,
    /// The final radius (the accuracy wanted).
    pub rhoend: f64,
    /// The largest number of evaluations of the problem (default `500 n`).
    pub max_evaluations: Option<usize>,
    /// The largest number of iterations (default `1000 n`).
    pub max_iterations: Option<usize>,
    /// The number of interpolation points, from `n + 1` to `(n + 1)(n + 2)/2` (default `2 n + 1`).
    pub npt: Option<usize>,
    /// The constraint violation accepted for a point to count as feasible (default `√ε`).
    pub feasibility_tol: f64,
    /// The run stops successfully at a feasible point with an objective at most this (default `−∞`).
    pub target: f64,
    /// Map the variables to the unit box `[−1, 1]ⁿ` first (SciPy's `scale`); needs finite bounds on every
    /// variable and is ignored otherwise.
    pub scale: bool,
    /// The most non-dominated points kept in the filter that the result is chosen from (default: all).
    pub filter_size: Option<usize>,
    /// Keep the objective and violation at every evaluation (the last `history_size` of them) in the result.
    pub store_history: bool,
    pub history_size: Option<usize>,
    /// The constants of the method (SciPy's keyword arguments); the defaults are SciPy's.
    pub constants: CobyqaConstants,
}

/// The constants of the method, with SciPy's defaults; [`CobyqaConstants::validate`] checks the ranges and
/// relations that SciPy enforces.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CobyqaConstants {
    pub decrease_radius_factor: f64,
    pub increase_radius_factor: f64,
    pub increase_radius_threshold: f64,
    pub decrease_radius_threshold: f64,
    pub decrease_resolution_factor: f64,
    pub large_resolution_threshold: f64,
    pub moderate_resolution_threshold: f64,
    pub low_ratio: f64,
    pub high_ratio: f64,
    pub very_low_ratio: f64,
    pub penalty_increase_threshold: f64,
    pub penalty_increase_factor: f64,
    pub short_step_threshold: f64,
    pub low_radius_factor: f64,
    pub byrd_omojokun_factor: f64,
    pub threshold_ratio_constraints: f64,
    pub large_shift_factor: f64,
    pub large_gradient_factor: f64,
    pub resolution_factor: f64,
    pub improve_tcg: bool,
}

impl Default for CobyqaConstants {
    fn default() -> Self {
        CobyqaConstants {
            decrease_radius_factor: 0.5,
            increase_radius_factor: std::f64::consts::SQRT_2,
            increase_radius_threshold: 2.0,
            decrease_radius_threshold: 1.4,
            decrease_resolution_factor: 0.1,
            large_resolution_threshold: 250.0,
            moderate_resolution_threshold: 16.0,
            low_ratio: 0.1,
            high_ratio: 0.7,
            very_low_ratio: 0.01,
            penalty_increase_threshold: 1.5,
            penalty_increase_factor: 2.0,
            short_step_threshold: 0.5,
            low_radius_factor: 0.1,
            byrd_omojokun_factor: 0.8,
            threshold_ratio_constraints: 2.0,
            large_shift_factor: 10.0,
            large_gradient_factor: 10.0,
            resolution_factor: 2.0,
            improve_tcg: true,
        }
    }
}

impl CobyqaConstants {
    /// The checks of SciPy's `_set_default_constants`.
    pub fn validate(&self) -> Result<(), ErrorsJSL> {
        let open01 = |v: f64| v > 0.0 && v < 1.0;
        let ok = open01(self.decrease_radius_factor)
            && self.increase_radius_threshold > 1.0
            && self.increase_radius_factor > 1.0
            && self.decrease_radius_threshold > 1.0
            && self.decrease_radius_threshold < self.increase_radius_factor
            && open01(self.decrease_resolution_factor)
            && self.large_resolution_threshold > 1.0
            && self.moderate_resolution_threshold > 1.0
            && self.moderate_resolution_threshold <= self.large_resolution_threshold
            && open01(self.low_ratio)
            && open01(self.high_ratio)
            && self.low_ratio <= self.high_ratio
            && open01(self.very_low_ratio)
            && self.penalty_increase_threshold >= 1.0
            && self.penalty_increase_factor > 1.0
            && self.penalty_increase_factor >= self.penalty_increase_threshold
            && open01(self.short_step_threshold)
            && open01(self.low_radius_factor)
            && open01(self.byrd_omojokun_factor)
            && self.threshold_ratio_constraints > 1.0
            && self.large_shift_factor >= 0.0
            && self.large_gradient_factor > 1.0
            && self.resolution_factor > 1.0;
        if ok { Ok(()) } else { Err(ErrorsJSL::InvalidInputRange("the constants of COBYQA are out of range (see CobyqaConstants::validate)")) }
    }
}

/// Linear constraints `a_ub x ≤ b_ub` and `a_eq x = b_eq` (rows of `a_ub`, `a_eq`), kept exact by
/// [`cobyqa_with`] instead of being modelled.
#[derive(Clone, Debug, Default)]
pub struct LinearConstraints {
    pub a_ub: Vec<Vec<f64>>,
    pub b_ub: Vec<f64>,
    pub a_eq: Vec<Vec<f64>>,
    pub b_eq: Vec<f64>,
}

impl Default for CobyqaOptions {
    fn default() -> Self {
        CobyqaOptions { rhobeg: 1.0, rhoend: 1e-6, max_evaluations: None, max_iterations: None, npt: None, feasibility_tol: EPS.sqrt(), target: f64::NEG_INFINITY, scale: false, filter_size: None, store_history: false, history_size: None, constants: CobyqaConstants::default() }
    }
}

impl CobyqaOptions {
    /// The defaults with the given initial and final radii.
    pub fn with_radii(rhobeg: f64, rhoend: f64) -> Self {
        CobyqaOptions { rhobeg, rhoend, ..Default::default() }
    }

    /// Limits on the evaluations and iterations.
    pub fn with_limits(mut self, max_evaluations: usize, max_iterations: usize) -> Self {
        self.max_evaluations = Some(max_evaluations);
        self.max_iterations = Some(max_iterations);
        self
    }

    /// The number of interpolation points.
    pub fn with_npt(mut self, npt: usize) -> Self {
        self.npt = Some(npt);
        self
    }

    /// Stop at a feasible point with an objective at most `target`.
    pub fn with_target(mut self, target: f64) -> Self {
        self.target = target;
        self
    }

    /// Scale the variables to the unit box (needs finite bounds).
    pub fn with_scale(mut self, scale: bool) -> Self {
        self.scale = scale;
        self
    }

    /// Limit the filter that the result is chosen from.
    pub fn with_filter_size(mut self, size: usize) -> Self {
        self.filter_size = Some(size);
        self
    }

    /// Keep the objective and violation of the last `size` evaluations in the result.
    pub fn with_history(mut self, size: usize) -> Self {
        self.store_history = true;
        self.history_size = Some(size);
        self
    }

    /// The constants of the method.
    pub fn with_constants(mut self, constants: CobyqaConstants) -> Self {
        self.constants = constants;
        self
    }
}

/// Why [`cobyqa`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CobyqaStatus {
    /// The resolution reached `rhoend`.
    RadiusReached,
    /// The target objective value was reached at a feasible point.
    TargetReached,
    /// The callback asked to stop.
    CallbackStop,
    /// Every variable is fixed by the bounds.
    AllFixed,
    /// The evaluation limit was reached.
    MaxEvaluations,
    /// The iteration limit was reached.
    MaxIterations,
    /// The bounds are infeasible (`lower > upper`).
    InfeasibleBounds,
    /// A linear algebra failure (a non-finite interpolation system).
    LinearAlgebra,
}

/// The result of [`cobyqa`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CobyqaResult {
    /// The best point found: feasible if one was seen (the least objective), otherwise the least penalised merit.
    pub x: Vec<f64>,
    pub fun: f64,
    /// The largest constraint violation at `x`.
    pub maxcv: f64,
    pub nfev: usize,
    pub nit: usize,
    pub success: bool,
    pub status: CobyqaStatus,
    /// The objective and violation at every evaluation (empty unless `store_history`).
    pub fun_history: Vec<f64>,
    pub maxcv_history: Vec<f64>,
}

enum Stop {
    Target,
    Callback,
    MaxEval,
    LinAlg,
}

// ---------------------------------------------------------------------------------------------
// Small dense helpers
// ---------------------------------------------------------------------------------------------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn add(a: &[f64], b: &[f64]) -> V {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn sub(a: &[f64], b: &[f64]) -> V {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn scaled(a: &[f64], s: f64) -> V {
    a.iter().map(|x| s * x).collect()
}

fn axpy(y: &mut [f64], s: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(a, b)| *a += s * b);
}

/// `A v` for `A` given by rows.
fn matvec(a: &[V], v: &[f64]) -> V {
    a.iter().map(|r| dot(r, v)).collect()
}

/// `Aᵀ w` for `A` given by rows (`n` columns).
fn matvec_t(a: &[V], w: &[f64], n: usize) -> V {
    let mut out = vec![0.0; n];
    for (r, wi) in a.iter().zip(w) {
        axpy(&mut out, *wi, r);
    }
    out
}

fn clip(x: &[f64], lo: &[f64], hi: &[f64]) -> V {
    x.iter().zip(lo.iter().zip(hi)).map(|(v, (l, h))| v.max(*l).min(*h)).collect()
}

fn get_arrays_tol(arrays: &[&[f64]]) -> f64 {
    let size = arrays.iter().map(|a| a.len()).max().unwrap_or(1).max(1) as f64;
    let weight = arrays.iter().map(|a| a.iter().filter(|v| v.is_finite()).fold(1.0f64, |m, v| m.max(v.abs()))).fold(1.0f64, f64::max);
    10.0 * EPS * size * weight
}

fn argmax_all(x: &[f64]) -> Vec<usize> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (0..x.len()).filter(|&i| x[i] >= m).collect()
}

fn argmin_all(x: &[f64]) -> Vec<usize> {
    let m = x.iter().cloned().fold(f64::INFINITY, f64::min);
    (0..x.len()).filter(|&i| x[i] <= m).collect()
}

fn argmin_first(x: &[f64]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] < x[b] {
            b = i;
        }
    }
    b
}

/// The distance to the trust-region boundary along `sd` from `step`: the largest `α ≥ 0` with
/// `‖step + α sd‖ ≤ delta`, or `None` when it is not determined (SciPy's `ZeroDivisionError`).
fn alpha_tr(step: &[f64], sd: &[f64], delta: f64) -> Option<f64> {
    let step_sd = dot(step, sd);
    let sd_sq = dot(sd, sd);
    let dist_tr_sq = delta * delta - dot(step, step);
    let temp = (step_sd * step_sd + sd_sq * dist_tr_sq).max(0.0).sqrt();
    if step_sd <= 0.0 && sd_sq > TINY * (temp - step_sd).abs() {
        Some(((temp - step_sd) / sd_sq).max(0.0))
    } else if (temp + step_sd).abs() > TINY * dist_tr_sq {
        Some((dist_tr_sq / (temp + step_sd)).max(0.0))
    } else {
        None
    }
}

/// Pivoted Householder QR of the `n × k` matrix whose columns are `cols`: the full orthogonal factor
/// `Q` (`n × n`, by columns) and the number of columns of `R` whose diagonal is not negligible against
/// its column (SciPy's `n_act`).
fn qr_pivot(cols: &[V], n: usize, tol_scale: usize) -> (usize, M) {
    let k = cols.len();
    // a[j] is column j of the working matrix.
    let mut a: Vec<V> = cols.to_vec();
    let mut perm: Vec<usize> = (0..k).collect();
    let mut vs: Vec<V> = Vec::new();
    let r = n.min(k);
    for j in 0..r {
        // Pivot: the remaining column of largest trailing norm.
        let mut best = j;
        let mut bn = -1.0;
        for c in j..k {
            let nn: f64 = a[c][j..].iter().map(|v| v * v).sum();
            if nn > bn {
                bn = nn;
                best = c;
            }
        }
        a.swap(j, best);
        perm.swap(j, best);
        let tail: f64 = a[j][j..].iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut v = vec![0.0; n];
        if tail > 0.0 {
            let alpha = if a[j][j] > 0.0 { -tail } else { tail };
            v[j..].copy_from_slice(&a[j][j..]);
            v[j] -= alpha;
            let vn = norm(&v);
            if vn > 0.0 {
                v.iter_mut().for_each(|t| *t /= vn);
                for c in j..k {
                    let s = 2.0 * dot(&v, &a[c]);
                    axpy(&mut a[c], -s, &v);
                }
            }
        }
        vs.push(v);
    }
    // R = a (upper triangle); n_act counts columns whose diagonal exceeds the threshold.
    let mut n_act = 0;
    for j in 0..r {
        let colnorm: f64 = (0..=j.min(r - 1)).map(|i| a[j][i] * a[j][i]).sum::<f64>().sqrt();
        if a[j][j].abs() >= 10.0 * EPS * tol_scale as f64 * colnorm {
            n_act += 1;
        }
    }
    // Q = H₀ H₁ … H_{r−1}: columns by applying the reflectors in reverse to the identity.
    let mut q: M = (0..n).map(|j| (0..n).map(|i| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for v in vs.iter().rev() {
        for col in q.iter_mut() {
            let s = 2.0 * dot(v, col);
            axpy(col, -s, v);
        }
    }
    (n_act, q)
}

/// `Q[:, n_act:] Q[:, n_act:]ᵀ g`: the projection onto the span of the trailing columns of `q`.
fn project_free(q: &[V], n_act: usize, g: &[f64]) -> V {
    let n = g.len();
    let mut out = vec![0.0; n];
    for col in &q[n_act..] {
        let c = dot(col, g);
        axpy(&mut out, c, col);
    }
    out
}

fn qr_tangential(aub: &[V], aeq: &[V], free_xl: &[bool], free_xu: &[bool], free_ub: &[bool]) -> (usize, M) {
    let n = free_xl.len();
    let mut cols: Vec<V> = aeq.to_vec();
    for (i, r) in aub.iter().enumerate() {
        if !free_ub[i] {
            cols.push(r.clone());
        }
    }
    for i in 0..n {
        if !free_xl[i] {
            let mut e = vec![0.0; n];
            e[i] = -1.0;
            cols.push(e);
        }
    }
    for i in 0..n {
        if !free_xu[i] {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            cols.push(e);
        }
    }
    qr_pivot(&cols, n, n)
}

fn qr_normal(aub: &[V], free_xl: &[bool], free_xu: &[bool], free_slack: &[bool], free_ub: &[bool]) -> (usize, M) {
    let m = aub.len();
    let n = free_xl.len();
    let dim = n + m;
    let mut cols: Vec<V> = Vec::new();
    for i in 0..m {
        if !free_ub[i] {
            let mut r = aub[i].clone();
            r.extend((0..m).map(|j| if j == i { -1.0 } else { 0.0 }));
            cols.push(r);
        }
    }
    for i in 0..m {
        if !free_slack[i] {
            let mut r = vec![0.0; n];
            r.extend((0..m).map(|j| if j == i { -1.0 } else { 0.0 }));
            cols.push(r);
        }
    }
    for i in 0..n {
        if !free_xl[i] {
            let mut r = vec![0.0; dim];
            r[i] = -1.0;
            cols.push(r);
        }
    }
    for i in 0..n {
        if !free_xu[i] {
            let mut r = vec![0.0; dim];
            r[i] = 1.0;
            cols.push(r);
        }
    }
    qr_pivot(&cols, dim, dim)
}

// ---------------------------------------------------------------------------------------------
// Geometry subsolvers
// ---------------------------------------------------------------------------------------------

fn cauchy_geom(cst: f64, grad: &[f64], curv: &dyn Fn(&[f64]) -> f64, xl: &[f64], xu: &[f64], delta: f64) -> (V, f64) {
    let n = grad.len();
    let mut fixed_xl: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 && grad[i] > 0.0).collect();
    let mut fixed_xu: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 && grad[i] < 0.0).collect();
    let mut cs = vec![0.0; n];
    for i in 0..n {
        if fixed_xl[i] {
            cs[i] = xl[i];
        }
        if fixed_xu[i] {
            cs[i] = xu[i];
        }
    }
    if norm(&cs) > delta {
        let mut working: Vec<bool> = (0..n).map(|i| fixed_xl[i] || fixed_xu[i]).collect();
        loop {
            let g_norm = (0..n).filter(|&i| working[i]).map(|i| grad[i] * grad[i]).sum::<f64>().sqrt();
            let rest: f64 = (0..n).filter(|&i| !working[i]).map(|i| cs[i] * cs[i]).sum();
            let delta_reduced = if delta * delta - rest >= 0.0 { (delta * delta - rest).sqrt() } else { f64::NAN };
            let mu = if g_norm > TINY * delta_reduced.abs() { (delta_reduced / g_norm).max(0.0) } else { break };
            for i in 0..n {
                if working[i] {
                    cs[i] = mu * grad[i];
                }
            }
            fixed_xl = (0..n).map(|i| working[i] && cs[i] < xl[i]).collect();
            fixed_xu = (0..n).map(|i| working[i] && cs[i] > xu[i]).collect();
            if !fixed_xl.iter().any(|&b| b) && !fixed_xu.iter().any(|&b| b) {
                break;
            }
            for i in 0..n {
                if fixed_xl[i] {
                    cs[i] = xl[i];
                }
                if fixed_xu[i] {
                    cs[i] = xu[i];
                }
                if fixed_xl[i] || fixed_xu[i] {
                    working[i] = false;
                }
            }
        }
    }
    let grad_step = dot(grad, &cs);
    if grad_step >= 0.0 {
        let s_norm = norm(&cs);
        let alpha_tr = if s_norm > TINY * delta { (delta / s_norm).max(0.0) } else { 0.0 };
        let curv_step = curv(&cs);
        let alpha_quad = if curv_step < -TINY * grad_step { (-grad_step / curv_step).max(0.0) } else { f64::INFINITY };
        let mut alpha_bd = f64::INFINITY;
        for i in 0..n {
            if xl[i] > f64::NEG_INFINITY && cs[i] < TINY * xl[i] {
                alpha_bd = alpha_bd.min(xl[i] / cs[i]);
            }
            if xu[i] < f64::INFINITY && cs[i] > TINY * xu[i] {
                alpha_bd = alpha_bd.min(xu[i] / cs[i]);
            }
        }
        let alpha = alpha_tr.min(alpha_quad).min(alpha_bd);
        let step = clip(&scaled(&cs, alpha), xl, xu);
        (step, cst + alpha * grad_step + 0.5 * alpha * alpha * curv_step)
    } else {
        (vec![0.0; n], cst)
    }
}

fn cauchy_geometry(cst: f64, grad: &[f64], curv: &dyn Fn(&[f64]) -> f64, xl: &[f64], xu: &[f64], delta: f64) -> V {
    let xl: V = xl.iter().map(|v| v.min(0.0)).collect();
    let xu: V = xu.iter().map(|v| v.max(0.0)).collect();
    let (s1, q1) = cauchy_geom(cst, grad, curv, &xl, &xu, delta);
    let neg: V = grad.iter().map(|g| -g).collect();
    let (s2, q2) = cauchy_geom(-cst, &neg, &|x: &[f64]| -curv(x), &xl, &xu, delta);
    if q1.abs() >= q2.abs() { s1 } else { s2 }
}

/// The best step along a line through the base point and an interpolation point, within the trust
/// region and the bounds (`xpt` holds the directions, one per vector).
fn spider_geometry(cst: f64, grad: &[f64], curv: &dyn Fn(&[f64]) -> f64, xpt: &[V], xl: &[f64], xu: &[f64], delta: f64) -> V {
    let n = grad.len();
    let xl: V = xl.iter().map(|v| v.min(0.0)).collect();
    let xu: V = xu.iter().map(|v| v.max(0.0)).collect();
    let mut step = vec![0.0; n];
    let mut q_val = cst;
    for p in xpt {
        let s_norm = norm(p);
        if s_norm <= TINY * delta {
            continue;
        }
        let alpha_tr = (delta / s_norm).max(0.0);
        // The bound limits (as SciPy computes them: the limits for the positive direction are
        // not tightened, only the clip below applies).
        let mut alpha_xl_pos = f64::NEG_INFINITY;
        let mut alpha_xu_neg = f64::NEG_INFINITY;
        for i in 0..n {
            if xl[i] > f64::NEG_INFINITY && p[i] > -TINY * xl[i] {
                alpha_xl_pos = alpha_xl_pos.max(xl[i] / p[i]);
            }
            if xu[i] < f64::INFINITY && p[i] < -TINY * xu[i] {
                alpha_xu_neg = alpha_xu_neg.max(xu[i] / p[i]);
            }
        }
        let alpha_bd_pos = f64::INFINITY;
        let alpha_bd_neg = alpha_xl_pos.max(alpha_xu_neg).min(0.0);
        let grad_step = dot(grad, p);
        let curv_step = curv(p);
        let alpha_quad_pos = if (grad_step >= 0.0 && curv_step < -TINY * grad_step) || (grad_step <= 0.0 && curv_step > -TINY * grad_step) { (-grad_step / curv_step).max(0.0) } else { f64::INFINITY };
        let alpha_quad_neg = if (grad_step >= 0.0 && curv_step > TINY * grad_step) || (grad_step <= 0.0 && curv_step < TINY * grad_step) { (-grad_step / curv_step).min(0.0) } else { f64::NEG_INFINITY };
        let mut alpha_pos = alpha_tr.min(alpha_bd_pos);
        let mut alpha_neg = (-alpha_tr).max(alpha_bd_neg);
        let q_at = |a: f64| cst + a * grad_step + 0.5 * a * a * curv_step;
        let mut q_pos = q_at(alpha_pos);
        let mut q_neg = q_at(alpha_neg);
        if alpha_quad_pos < alpha_pos {
            let qq = q_at(alpha_quad_pos);
            if qq.abs() > q_pos.abs() {
                alpha_pos = alpha_quad_pos;
                q_pos = qq;
            }
        }
        if alpha_quad_neg > alpha_neg {
            let qq = q_at(alpha_quad_neg);
            if qq.abs() > q_neg.abs() {
                alpha_neg = alpha_quad_neg;
                q_neg = qq;
            }
        }
        if q_pos.abs() >= q_neg.abs() && q_pos.abs() > q_val.abs() {
            step = clip(&scaled(p, alpha_pos), &xl, &xu);
            q_val = q_pos;
        } else if q_neg.abs() > q_pos.abs() && q_neg.abs() > q_val.abs() {
            step = clip(&scaled(p, alpha_neg), &xl, &xu);
            q_val = q_neg;
        }
    }
    step
}

// ---------------------------------------------------------------------------------------------
// Trust-region subsolvers
// ---------------------------------------------------------------------------------------------

/// The tangential step with bounds only (truncated conjugate gradient, then an improving search on
/// the boundary of the trust region).
fn tangential_bound(grad0: &[f64], hess_prod: &dyn Fn(&[f64]) -> V, xl: &[f64], xu: &[f64], delta: f64, improve_tcg: bool) -> V {
    let n = grad0.len();
    let xl: V = xl.iter().map(|v| v.min(0.0)).collect();
    let xu: V = xu.iter().map(|v| v.max(0.0)).collect();
    let mut grad = grad0.to_vec();
    let grad_orig = grad0.to_vec();
    let mut free_bd: Vec<bool> = (0..n).map(|i| (xl[i] < 0.0 || grad[i] < 0.0) && (xu[i] > 0.0 || grad[i] > 0.0)).collect();
    let mut step = vec![0.0; n];
    let mut sd = vec![0.0; n];
    for i in 0..n {
        if free_bd[i] {
            sd[i] = -grad[i];
        }
    }
    let mut k = 0;
    let mut reduct = 0.0;
    let mut boundary_reached = false;
    while k < free_bd.iter().filter(|&&b| b).count() {
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * 1.0f64.max(norm(&grad)) {
            break;
        }
        let Some(a_tr) = alpha_tr(&step, &sd, delta) else { break };
        if -a_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let hess_sd = hess_prod(&sd);
        let curv_sd = dot(&sd, &hess_sd);
        let alpha_quad = if curv_sd > TINY * grad_sd.abs() { (-grad_sd / curv_sd).max(0.0) } else { f64::INFINITY };
        let mut alpha = a_tr.min(alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv_sd) <= 1e-8 * reduct {
            break;
        }
        let mut all_xl = vec![f64::INFINITY; n];
        let mut all_xu = vec![f64::INFINITY; n];
        for i in 0..n {
            if xl[i] > f64::NEG_INFINITY && sd[i] < -TINY * (xl[i] - step[i]).abs() {
                all_xl[i] = ((xl[i] - step[i]) / sd[i]).max(0.0);
            }
            if xu[i] < f64::INFINITY && sd[i] > TINY * (xu[i] - step[i]).abs() {
                all_xu[i] = ((xu[i] - step[i]) / sd[i]).max(0.0);
            }
        }
        let alpha_xl = all_xl.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_xu = all_xu.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_bd = alpha_xl.min(alpha_xu);
        alpha = alpha.min(alpha_bd);
        if alpha > 0.0 {
            for i in 0..n {
                if free_bd[i] {
                    step[i] = (step[i] + alpha * sd[i]).max(xl[i]).min(xu[i]);
                }
            }
            axpy(&mut grad, alpha, &hess_sd);
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv_sd);
        }
        if alpha < a_tr.min(alpha_bd) {
            let gh: f64 = (0..n).filter(|&i| free_bd[i]).map(|i| grad[i] * hess_sd[i]).sum();
            let beta = gh / curv_sd;
            for i in 0..n {
                sd[i] = if free_bd[i] { beta * sd[i] - grad[i] } else { 0.0 };
            }
            k += 1;
        } else if alpha < a_tr {
            let i_new;
            if alpha_xl <= alpha {
                i_new = argmin_first(&all_xl);
                step[i_new] = xl[i_new];
            } else {
                i_new = argmin_first(&all_xu);
                step[i_new] = xu[i_new];
            }
            free_bd[i_new] = false;
            for i in 0..n {
                sd[i] = if free_bd[i] { -grad[i] } else { 0.0 };
            }
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in argmin_all(&all_xl) {
                    step[i] = xl[i];
                    free_bd[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in argmin_all(&all_xu) {
                    step[i] = xu[i];
                    free_bd[i] = false;
                }
            }
            boundary_reached = true;
            break;
        }
    }
    if improve_tcg && boundary_reached {
        let step_base = step.clone();
        let comparator = dot(&grad_orig, &step_base) + 0.5 * dot(&step_base, &hess_prod(&step_base));
        while free_bd.iter().any(|&b| b) {
            let idx: Vec<usize> = (0..n).filter(|&i| free_bd[i]).collect();
            let step_sq: f64 = idx.iter().map(|&i| step[i] * step[i]).sum();
            let grad_sq: f64 = idx.iter().map(|&i| grad[i] * grad[i]).sum();
            let grad_step: f64 = idx.iter().map(|&i| grad[i] * step[i]).sum();
            let grad_sd = -(step_sq * grad_sq - grad_step * grad_step).max(0.0).sqrt();
            for i in 0..n {
                sd[i] = if free_bd[i] { grad_step * step[i] - step_sq * grad[i] } else { 0.0 };
            }
            if grad_sd >= -1e-8 * reduct || idx.iter().any(|&i| grad_sd >= -TINY * sd[i].abs()) {
                break;
            }
            for &i in &idx {
                sd[i] /= -grad_sd;
            }
            let mut temp_xl = vec![0.0; n];
            let mut temp_xu = vec![0.0; n];
            for &i in &idx {
                temp_xl[i] = step[i] * step[i] + sd[i] * sd[i] - xl[i] * xl[i];
                temp_xu[i] = step[i] * step[i] + sd[i] * sd[i] - xu[i] * xu[i];
            }
            for i in 0..n {
                if temp_xl[i] > 0.0 {
                    temp_xl[i] = temp_xl[i].sqrt() - sd[i];
                }
                if temp_xu[i] > 0.0 {
                    temp_xu[i] = temp_xu[i].sqrt() + sd[i];
                }
            }
            let dist_xl: V = (0..n).map(|i| (step[i] - xl[i]).max(0.0)).collect();
            let dist_xu: V = (0..n).map(|i| (xu[i] - step[i]).max(0.0)).collect();
            let mut all_t_xl = vec![1.0f64; n];
            let mut all_t_xu = vec![1.0f64; n];
            for i in 0..n {
                if temp_xl[i] > TINY * dist_xl[i] {
                    all_t_xl[i] = all_t_xl[i].min(dist_xl[i] / temp_xl[i]);
                }
                if temp_xu[i] > TINY * dist_xu[i] {
                    all_t_xu[i] = all_t_xu[i].min(dist_xu[i] / temp_xu[i]);
                }
            }
            let t_xl = all_t_xl.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_xu = all_t_xu.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_bd = t_xl.min(t_xu);
            let hess_step = hess_prod(&step);
            let hess_sd = hess_prod(&sd);
            let curv_step = dot(&step, &hess_step);
            let curv_sd = dot(&sd, &hess_sd);
            let curv_step_sd = dot(&step, &hess_sd);
            let n_samples = (((20 - 3) as f64) * t_bd + 3.0) as usize;
            let t_samples: V = (0..n_samples).map(|j| if n_samples == 1 { t_bd } else { t_bd / n_samples as f64 + (t_bd - t_bd / n_samples as f64) * j as f64 / (n_samples - 1) as f64 }).collect();
            let sin_values: V = t_samples.iter().map(|t| 2.0 * t / (1.0 + t * t)).collect();
            let all_reduct: V = (0..n_samples).map(|j| sin_values[j] * (grad_step * t_samples[j] - grad_sd - t_samples[j] * curv_step + sin_values[j] * (t_samples[j] * curv_step_sd - 0.5 * (curv_sd - curv_step)))).collect();
            if all_reduct.iter().all(|&r| r <= 0.0) {
                break;
            }
            let i_max = argmax_all(&all_reduct)[0];
            let cos_value = (1.0 - t_samples[i_max] * t_samples[i_max]) / (1.0 + t_samples[i_max] * t_samples[i_max]);
            for &i in &idx {
                step[i] = cos_value * step[i] + sin_values[i_max] * sd[i];
            }
            for i in 0..n {
                grad[i] += (cos_value - 1.0) * hess_step[i] + sin_values[i_max] * hess_sd[i];
            }
            reduct += all_reduct[i_max];
            if t_bd < 1.0 && i_max == n_samples - 1 {
                if t_xl <= t_bd {
                    for i in argmin_all(&all_t_xl) {
                        step[i] = xl[i];
                        free_bd[i] = false;
                    }
                }
                if t_xu <= t_bd {
                    for i in argmin_all(&all_t_xu) {
                        step[i] = xu[i];
                        free_bd[i] = false;
                    }
                }
            } else {
                break;
            }
        }
        if dot(&grad_orig, &step) + 0.5 * dot(&step, &hess_prod(&step)) > comparator {
            step = step_base;
        }
    }
    step
}

/// The tangential step with linearised constraints too (the inequalities in `aub s ≤ bub`, the
/// equalities `aeq s = 0`).
#[allow(clippy::too_many_arguments)]
fn tangential_constrained(grad0: &[f64], hess_prod: &dyn Fn(&[f64]) -> V, xl: &[f64], xu: &[f64], aub: &[V], bub: &[f64], aeq: &[V], delta: f64, improve_tcg: bool) -> V {
    let n = grad0.len();
    let xl: V = xl.iter().map(|v| v.min(0.0)).collect();
    let xu: V = xu.iter().map(|v| v.max(0.0)).collect();
    let bub: V = bub.iter().map(|v| v.max(0.0)).collect();
    let mut grad = grad0.to_vec();
    let grad_orig = grad0.to_vec();
    let mut free_xl: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 || grad[i] < 0.0).collect();
    let mut free_xu: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 || grad[i] > 0.0).collect();
    let mut free_ub: Vec<bool> = (0..aub.len()).map(|i| bub[i] > 0.0 || dot(&aub[i], &grad) > 0.0).collect();
    let (mut n_act, mut q) = qr_tangential(aub, aeq, &free_xl, &free_xu, &free_ub);
    let mut step = vec![0.0; n];
    let mut sd: V = project_free(&q, n_act, &grad).iter().map(|v| -v).collect();
    let mut resid = bub.clone();
    let mut k = 0;
    let mut reduct = 0.0;
    let mut boundary_reached = false;
    while k < n - n_act {
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * 1.0f64.max(norm(&grad)) {
            break;
        }
        let Some(a_tr) = alpha_tr(&step, &sd, delta) else { break };
        if -a_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let hess_sd = hess_prod(&sd);
        let curv_sd = dot(&sd, &hess_sd);
        let alpha_quad = if curv_sd > TINY * grad_sd.abs() { (-grad_sd / curv_sd).max(0.0) } else { f64::INFINITY };
        let mut alpha = a_tr.min(alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv_sd) <= 1e-8 * reduct {
            break;
        }
        let mut all_xl = vec![f64::INFINITY; n];
        let mut all_xu = vec![f64::INFINITY; n];
        for i in 0..n {
            if free_xl[i] && xl[i] > f64::NEG_INFINITY && sd[i] < -TINY * (xl[i] - step[i]).abs() {
                all_xl[i] = ((xl[i] - step[i]) / sd[i]).max(0.0);
            }
            if free_xu[i] && xu[i] < f64::INFINITY && sd[i] > TINY * (xu[i] - step[i]).abs() {
                all_xu[i] = ((xu[i] - step[i]) / sd[i]).max(0.0);
            }
        }
        let alpha_xl = all_xl.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_xu = all_xu.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_bd = alpha_xl.min(alpha_xu);
        let aub_sd = matvec(aub, &sd);
        let mut all_ub = vec![f64::INFINITY; aub.len()];
        for i in 0..aub.len() {
            if free_ub[i] && aub_sd[i] > TINY * resid[i].abs() {
                all_ub[i] = resid[i] / aub_sd[i];
            }
        }
        let alpha_ub = all_ub.iter().cloned().fold(f64::INFINITY, f64::min);
        alpha = alpha.min(alpha_bd).min(alpha_ub);
        if alpha > 0.0 {
            step = clip(&add(&step, &scaled(&sd, alpha)), &xl, &xu);
            axpy(&mut grad, alpha, &hess_sd);
            for i in 0..resid.len() {
                resid[i] = (resid[i] - alpha * aub_sd[i]).max(0.0);
            }
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv_sd);
        }
        if alpha < a_tr.min(alpha_bd).min(alpha_ub) {
            let grad_proj = project_free(&q, n_act, &grad);
            let beta = dot(&grad_proj, &hess_sd) / curv_sd;
            sd = sub(&scaled(&sd, beta), &grad_proj);
            k += 1;
        } else if alpha < a_tr {
            if alpha_xl <= alpha {
                let i = argmin_first(&all_xl);
                step[i] = xl[i];
                free_xl[i] = false;
            } else if alpha_xu <= alpha {
                let i = argmin_first(&all_xu);
                step[i] = xu[i];
                free_xu[i] = false;
            } else {
                let i = argmin_first(&all_ub);
                free_ub[i] = false;
            }
            (n_act, q) = qr_tangential(aub, aeq, &free_xl, &free_xu, &free_ub);
            sd = project_free(&q, n_act, &grad).iter().map(|v| -v).collect();
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in argmin_all(&all_xl) {
                    step[i] = xl[i];
                    free_xl[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in argmin_all(&all_xu) {
                    step[i] = xu[i];
                    free_xu[i] = false;
                }
            }
            if alpha_ub <= alpha {
                for i in argmin_all(&all_ub) {
                    free_ub[i] = false;
                }
            }
            (n_act, q) = qr_tangential(aub, aeq, &free_xl, &free_xu, &free_ub);
            boundary_reached = true;
            break;
        }
    }
    if improve_tcg && boundary_reached && n_act < n {
        let step_base = step.clone();
        while n_act < n {
            let step_proj = project_free(&q, n_act, &step);
            let grad_proj = project_free(&q, n_act, &grad);
            let step_sq = dot(&step_proj, &step_proj);
            let grad_sq = dot(&grad_proj, &grad_proj);
            let grad_step = dot(&grad_proj, &step_proj);
            let grad_sd = -(step_sq * grad_sq - grad_step * grad_step).max(0.0).sqrt();
            let mut sd = project_free(&q, n_act, &sub(&scaled(&step, grad_step), &scaled(&grad, step_sq)));
            if grad_sd >= -1e-8 * reduct || sd.iter().any(|v| grad_sd >= -TINY * v.abs()) {
                break;
            }
            sd.iter_mut().for_each(|v| *v /= -grad_sd);
            let mut temp_xl = vec![0.0; n];
            let mut temp_xu = vec![0.0; n];
            let dist_xl: V = (0..n).map(|i| (step[i] - xl[i]).max(0.0)).collect();
            let dist_xu: V = (0..n).map(|i| (xu[i] - step[i]).max(0.0)).collect();
            for i in 0..n {
                if free_xl[i] {
                    temp_xl[i] = sd[i] * sd[i] - dist_xl[i] * (dist_xl[i] - 2.0 * step_proj[i]);
                }
                if free_xu[i] {
                    temp_xu[i] = sd[i] * sd[i] - dist_xu[i] * (dist_xu[i] + 2.0 * step_proj[i]);
                }
                if temp_xl[i] > 0.0 {
                    temp_xl[i] = temp_xl[i].sqrt() - sd[i];
                }
                if temp_xu[i] > 0.0 {
                    temp_xu[i] = temp_xu[i].sqrt() + sd[i];
                }
            }
            let mut all_t_xl = vec![1.0f64; n];
            let mut all_t_xu = vec![1.0f64; n];
            for i in 0..n {
                if temp_xl[i] > TINY * dist_xl[i] {
                    all_t_xl[i] = all_t_xl[i].min(dist_xl[i] / temp_xl[i]);
                }
                if temp_xu[i] > TINY * dist_xu[i] {
                    all_t_xu[i] = all_t_xu[i].min(dist_xu[i] / temp_xu[i]);
                }
            }
            let t_xl = all_t_xl.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_xu = all_t_xu.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_bd = t_xl.min(t_xu);
            let aub_step = matvec(aub, &step_proj);
            let aub_sd = matvec(aub, &sd);
            let mut temp_ub = vec![0.0; aub.len()];
            for i in 0..aub.len() {
                if free_ub[i] {
                    temp_ub[i] = aub_sd[i] * aub_sd[i] - resid[i] * (resid[i] + 2.0 * aub_step[i]);
                }
                if temp_ub[i] > 0.0 {
                    temp_ub[i] = temp_ub[i].sqrt() + aub_sd[i];
                }
            }
            let mut all_t_ub = vec![1.0f64; aub.len()];
            for i in 0..aub.len() {
                if temp_ub[i] > TINY * resid[i] {
                    all_t_ub[i] = all_t_ub[i].min(resid[i] / temp_ub[i]);
                }
            }
            let t_ub = all_t_ub.iter().cloned().fold(1.0, f64::min);
            let t_min = t_bd.min(t_ub);
            let hess_step = hess_prod(&step_proj);
            let hess_sd = hess_prod(&sd);
            let curv_step = dot(&step_proj, &hess_step);
            let curv_sd = dot(&sd, &hess_sd);
            let curv_step_sd = dot(&step_proj, &hess_sd);
            let n_samples = (((20 - 3) as f64) * t_min + 3.0) as usize;
            let t_samples: V = (0..n_samples).map(|j| if n_samples == 1 { t_min } else { t_min / n_samples as f64 + (t_min - t_min / n_samples as f64) * j as f64 / (n_samples - 1) as f64 }).collect();
            let sin_values: V = t_samples.iter().map(|t| 2.0 * t / (1.0 + t * t)).collect();
            let all_reduct: V = (0..n_samples).map(|j| sin_values[j] * (grad_step * t_samples[j] - grad_sd - sin_values[j] * (0.5 * t_samples[j] * t_samples[j] * curv_step - 2.0 * t_samples[j] * curv_step_sd + 0.5 * curv_sd))).collect();
            if all_reduct.iter().all(|&r| r <= 0.0) {
                break;
            }
            let i_max = argmax_all(&all_reduct)[0];
            let cos_value = (1.0 - t_samples[i_max] * t_samples[i_max]) / (1.0 + t_samples[i_max] * t_samples[i_max]);
            let mut moved = step.clone();
            axpy(&mut moved, cos_value - 1.0, &step_proj);
            axpy(&mut moved, sin_values[i_max], &sd);
            step = clip(&moved, &xl, &xu);
            axpy(&mut grad, cos_value - 1.0, &hess_step);
            axpy(&mut grad, sin_values[i_max], &hess_sd);
            for i in 0..resid.len() {
                resid[i] = (resid[i] - (cos_value - 1.0) * aub_step[i] - sin_values[i_max] * aub_sd[i]).max(0.0);
            }
            reduct += all_reduct[i_max];
            if t_min < 1.0 && i_max == n_samples - 1 {
                if t_xl <= t_min {
                    for i in argmin_all(&all_t_xl) {
                        step[i] = xl[i];
                        free_xl[i] = false;
                    }
                }
                if t_xu <= t_min {
                    for i in argmin_all(&all_t_xu) {
                        step[i] = xu[i];
                        free_xl[i] = false;
                    }
                }
                if t_ub <= t_min {
                    for i in argmin_all(&all_t_ub) {
                        free_ub[i] = false;
                    }
                }
                (n_act, q) = qr_tangential(aub, aeq, &free_xl, &free_xu, &free_ub);
            } else {
                break;
            }
        }
        if dot(&grad_orig, &step) + 0.5 * dot(&step, &hess_prod(&step)) > dot(&grad_orig, &step_base) + 0.5 * dot(&step_base, &hess_prod(&step_base)) {
            step = step_base;
        }
    }
    step
}

/// The normal step: reduces the violation of the linearised constraints `aub s ≤ bub`, `aeq s = beq`
/// within the bounds and a trust region of radius `delta`.
#[allow(clippy::too_many_arguments)]
fn normal_step(aub: &[V], bub: &[f64], aeq: &[V], beq: &[f64], xl: &[f64], xu: &[f64], delta: f64, improve_tcg: bool) -> V {
    let n = xl.len();
    let m = aub.len();
    let xl: V = xl.iter().map(|v| v.min(0.0)).collect();
    let xu: V = xu.iter().map(|v| v.max(0.0)).collect();
    // grad = [aeqᵀ(−beq); max(0, −bub)] (the point s = 0 of the stacked variables (s, slack)).
    let neg_beq: V = beq.iter().map(|v| -v).collect();
    let mut grad: V = matvec_t(aeq, &neg_beq, n);
    grad.extend(bub.iter().map(|v| (-v).max(0.0)));
    let mut free_xl: Vec<bool> = (0..n).map(|i| xl[i] < 0.0 || grad[i] < 0.0).collect();
    let mut free_xu: Vec<bool> = (0..n).map(|i| xu[i] > 0.0 || grad[i] > 0.0).collect();
    let mut free_slack: Vec<bool> = bub.iter().map(|&b| b < 0.0).collect();
    let mut free_ub: Vec<bool> = (0..m).map(|i| bub[i] > 0.0 || dot(&aub[i], &grad[..n]) - grad[n + i] > 0.0).collect();
    let (mut n_act, mut q) = qr_normal(aub, &free_xl, &free_xu, &free_slack, &free_ub);
    let delta_slack = (dot(beq, beq) + dot(&grad[n..], &grad[n..])).sqrt();
    let mut step = vec![0.0; n];
    let mut sd: V = project_free(&q, n_act, &grad).iter().map(|v| -v).collect();
    let mut resid: V = (0..m).map(|i| bub[i] + grad[n + i]).collect();
    let mut k = 0;
    let mut reduct = 0.0;
    let mut boundary_reached = false;
    while k < n + m - n_act {
        let grad_sd = dot(&grad, &sd);
        if grad_sd >= -10.0 * EPS * n as f64 * 1.0f64.max(norm(&grad)) {
            break;
        }
        let mut a_tr = alpha_tr(&step, &sd[..n], delta).unwrap_or(f64::INFINITY);
        if let Some(a2) = alpha_tr(&grad[n..], &sd[n..], delta_slack) {
            a_tr = a_tr.min(a2);
        }
        if -a_tr * grad_sd <= 1e-8 * reduct {
            break;
        }
        let mut hess_sd: V = matvec_t(aeq, &matvec(aeq, &sd[..n]), n);
        hess_sd.extend_from_slice(&sd[n..]);
        let curv_sd = dot(&sd, &hess_sd);
        let alpha_quad = if curv_sd > TINY * grad_sd.abs() { (-grad_sd / curv_sd).max(0.0) } else { f64::INFINITY };
        let mut alpha = a_tr.min(alpha_quad);
        if -alpha * (grad_sd + 0.5 * alpha * curv_sd) <= 1e-8 * reduct {
            break;
        }
        let mut all_xl = vec![f64::INFINITY; n];
        let mut all_xu = vec![f64::INFINITY; n];
        let mut all_slack = vec![f64::INFINITY; m];
        for i in 0..n {
            if free_xl[i] && xl[i] > f64::NEG_INFINITY && sd[i] < -TINY * (xl[i] - step[i]).abs() {
                all_xl[i] = ((xl[i] - step[i]) / sd[i]).max(0.0);
            }
            if free_xu[i] && xu[i] < f64::INFINITY && sd[i] > TINY * (xu[i] - step[i]).abs() {
                all_xu[i] = ((xu[i] - step[i]) / sd[i]).max(0.0);
            }
        }
        for i in 0..m {
            if free_slack[i] && sd[n + i] < -TINY * grad[n + i].abs() {
                all_slack[i] = (-grad[n + i] / sd[n + i]).max(0.0);
            }
        }
        let alpha_xl = all_xl.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_xu = all_xu.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_slack = all_slack.iter().cloned().fold(f64::INFINITY, f64::min);
        let alpha_bd = alpha_xl.min(alpha_xu).min(alpha_slack);
        let aub_sd: V = (0..m).map(|i| dot(&aub[i], &sd[..n]) - sd[n + i]).collect();
        let mut all_ub = vec![f64::INFINITY; m];
        for i in 0..m {
            if free_ub[i] && aub_sd[i] > TINY * resid[i].abs() {
                all_ub[i] = resid[i] / aub_sd[i];
            }
        }
        let alpha_ub = all_ub.iter().cloned().fold(f64::INFINITY, f64::min);
        alpha = alpha.min(alpha_bd).min(alpha_ub);
        if alpha > 0.0 {
            step = clip(&add(&step, &scaled(&sd[..n], alpha)), &xl, &xu);
            axpy(&mut grad, alpha, &hess_sd);
            for i in 0..m {
                resid[i] = (resid[i] - alpha * aub_sd[i]).max(0.0);
            }
            reduct -= alpha * (grad_sd + 0.5 * alpha * curv_sd);
        }
        if alpha < a_tr.min(alpha_bd).min(alpha_ub) {
            let grad_proj = project_free(&q, n_act, &grad);
            let beta = dot(&grad_proj, &hess_sd) / curv_sd;
            sd = sub(&scaled(&sd, beta), &grad_proj);
            k += 1;
        } else if alpha < a_tr {
            if alpha_xl <= alpha {
                let i = argmin_first(&all_xl);
                step[i] = xl[i];
                free_xl[i] = false;
            } else if alpha_xu <= alpha {
                let i = argmin_first(&all_xu);
                step[i] = xu[i];
                free_xu[i] = false;
            } else if alpha_slack <= alpha {
                let i = argmin_first(&all_slack);
                free_slack[i] = false;
            } else {
                let i = argmin_first(&all_ub);
                free_ub[i] = false;
            }
            (n_act, q) = qr_normal(aub, &free_xl, &free_xu, &free_slack, &free_ub);
            sd = project_free(&q, n_act, &grad).iter().map(|v| -v).collect();
            k = 0;
        } else {
            if alpha_xl <= alpha {
                for i in argmin_all(&all_xl) {
                    step[i] = xl[i];
                    free_xl[i] = false;
                }
            }
            if alpha_xu <= alpha {
                for i in argmin_all(&all_xu) {
                    step[i] = xu[i];
                    free_xu[i] = false;
                }
            }
            boundary_reached = true;
            break;
        }
    }
    if improve_tcg && boundary_reached {
        let step_base = step.clone();
        let mut free_bd: Vec<bool> = (0..n).map(|i| free_xl[i] && free_xu[i]).collect();
        let resid_grad = |s: &[f64]| -> V {
            let ru: V = (0..m).map(|i| (dot(&aub[i], s) - bub[i]).max(0.0)).collect();
            let re: V = (0..aeq.len()).map(|i| dot(&aeq[i], s) - beq[i]).collect();
            add(&matvec_t(aub, &ru, n), &matvec_t(aeq, &re, n))
        };
        let mut grad = resid_grad(&step);
        let mut sd = vec![0.0; n];
        while free_bd.iter().any(|&b| b) {
            let idx: Vec<usize> = (0..n).filter(|&i| free_bd[i]).collect();
            let step_sq: f64 = idx.iter().map(|&i| step[i] * step[i]).sum();
            let grad_sq: f64 = idx.iter().map(|&i| grad[i] * grad[i]).sum();
            let grad_step: f64 = idx.iter().map(|&i| grad[i] * step[i]).sum();
            let grad_sd = -(step_sq * grad_sq - grad_step * grad_step).max(0.0).sqrt();
            for i in 0..n {
                sd[i] = if free_bd[i] { grad_step * step[i] - step_sq * grad[i] } else { 0.0 };
            }
            if grad_sd >= -1e-8 * reduct || idx.iter().any(|&i| grad_sd >= -TINY * sd[i].abs()) {
                break;
            }
            for &i in &idx {
                sd[i] /= -grad_sd;
            }
            let mut temp_xl = vec![0.0; n];
            let mut temp_xu = vec![0.0; n];
            for &i in &idx {
                temp_xl[i] = step[i] * step[i] + sd[i] * sd[i] - xl[i] * xl[i];
                temp_xu[i] = step[i] * step[i] + sd[i] * sd[i] - xu[i] * xu[i];
            }
            for i in 0..n {
                if temp_xl[i] > 0.0 {
                    temp_xl[i] = temp_xl[i].sqrt() - sd[i];
                }
                if temp_xu[i] > 0.0 {
                    temp_xu[i] = temp_xu[i].sqrt() + sd[i];
                }
            }
            let dist_xl: V = (0..n).map(|i| (step[i] - xl[i]).max(0.0)).collect();
            let dist_xu: V = (0..n).map(|i| (xu[i] - step[i]).max(0.0)).collect();
            let mut all_t_xl = vec![1.0f64; n];
            let mut all_t_xu = vec![1.0f64; n];
            for i in 0..n {
                if temp_xl[i] > TINY * dist_xl[i] {
                    all_t_xl[i] = all_t_xl[i].min(dist_xl[i] / temp_xl[i]);
                }
                if temp_xu[i] > TINY * dist_xu[i] {
                    all_t_xu[i] = all_t_xu[i].min(dist_xu[i] / temp_xu[i]);
                }
            }
            let t_xl = all_t_xl.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_xu = all_t_xu.iter().cloned().fold(f64::INFINITY, f64::min);
            let t_bd = t_xl.min(t_xu);
            let n_samples = (((20 - 3) as f64) * t_bd + 3.0) as usize;
            let t_samples: V = (0..n_samples).map(|j| if n_samples == 1 { t_bd } else { t_bd / n_samples as f64 + (t_bd - t_bd / n_samples as f64) * j as f64 / (n_samples - 1) as f64 }).collect();
            let viol = |s: &[f64]| -> f64 {
                let a: f64 = (0..m).map(|i| (dot(&aub[i], s) - bub[i]).max(0.0).powi(2)).sum();
                let b: f64 = (0..aeq.len()).map(|i| (dot(&aeq[i], s) - beq[i]).powi(2)).sum();
                a + b
            };
            let base_viol = viol(&step);
            let step_proj: V = (0..n).map(|i| if free_bd[i] { step[i] } else { 0.0 }).collect();
            let all_reduct: V = (0..n_samples)
                .map(|j| {
                    let t = t_samples[j];
                    let sv = 2.0 * t / (1.0 + t * t);
                    let alt: V = (0..n).map(|i| step[i] + sv * (sd[i] - t * step_proj[i])).collect();
                    let alt = clip(&alt, &xl, &xu);
                    0.5 * (base_viol - viol(&alt))
                })
                .collect();
            if all_reduct.iter().all(|&r| r <= 0.0) {
                break;
            }
            let i_max = argmax_all(&all_reduct)[0];
            let t = t_samples[i_max];
            let cos_value = (1.0 - t * t) / (1.0 + t * t);
            let sin_value = 2.0 * t / (1.0 + t * t);
            for &i in &idx {
                step[i] = cos_value * step[i] + sin_value * sd[i];
            }
            grad = resid_grad(&step);
            reduct += all_reduct[i_max];
            if t_bd < 1.0 && i_max == n_samples - 1 {
                if t_xl <= t_bd {
                    for i in argmin_all(&all_t_xl) {
                        step[i] = xl[i];
                        free_bd[i] = false;
                    }
                }
                if t_xu <= t_bd {
                    for i in argmin_all(&all_t_xu) {
                        step[i] = xu[i];
                        free_bd[i] = false;
                    }
                }
            } else {
                break;
            }
        }
        let viol = |s: &[f64]| -> f64 {
            let a: f64 = (0..m).map(|i| (dot(&aub[i], s) - bub[i]).max(0.0).powi(2)).sum();
            let b: f64 = (0..aeq.len()).map(|i| (dot(&aeq[i], s) - beq[i]).powi(2)).sum();
            a + b
        };
        if viol(&step) > viol(&step_base) {
            step = step_base;
        }
    }
    step
}

// ---------------------------------------------------------------------------------------------
// Interpolation set and quadratic models
// ---------------------------------------------------------------------------------------------

struct Eig {
    values: Vec<f64>,
    /// Eigenvectors, one per entry of `values` (columns of the eigenvector matrix).
    vectors: Vec<V>,
    right_scaling: V,
}

struct Interp {
    n: usize,
    x_base: V,
    /// The interpolation points relative to `x_base`: `xpt[k]` is point `k`.
    xpt: Vec<V>,
    cache: RefCell<Option<Eig>>,
}

impl Interp {
    fn npt(&self) -> usize {
        self.xpt.len()
    }

    fn point(&self, k: usize) -> V {
        add(&self.x_base, &self.xpt[k])
    }

    fn invalidate(&self) {
        *self.cache.borrow_mut() = None;
    }

    fn with_eig<R>(&self, f: impl FnOnce(&Eig) -> R) -> Result<R, Stop> {
        if self.cache.borrow().is_none() {
            let (n, npt) = (self.n, self.npt());
            let scale = self.xpt.iter().map(|p| norm(p)).fold(EPS, f64::max);
            let xs: Vec<V> = self.xpt.iter().map(|p| p.iter().map(|v| v / scale).collect()).collect();
            let dim = npt + n + 1;
            let mut a = Array2::<f64>::zeros((dim, dim));
            for i in 0..npt {
                for j in 0..npt {
                    let d = dot(&xs[i], &xs[j]);
                    a[[i, j]] = 0.5 * d * d;
                }
                a[[i, npt]] = 1.0;
                a[[npt, i]] = 1.0;
                for r in 0..n {
                    a[[i, npt + 1 + r]] = xs[i][r];
                    a[[npt + 1 + r, i]] = xs[i][r];
                }
            }
            if a.iter().any(|v| !v.is_finite()) {
                return Err(Stop::LinAlg);
            }
            let (values, vecs) = a.eigh(UPLO::Lower).map_err(|_| Stop::LinAlg)?;
            let vectors: Vec<V> = (0..dim).map(|j| (0..dim).map(|i| vecs[[i, j]]).collect()).collect();
            let mut right_scaling = vec![0.0; dim];
            for k in 0..npt {
                right_scaling[k] = 1.0 / (scale * scale);
            }
            right_scaling[npt] = scale * scale;
            for r in 0..n {
                right_scaling[npt + 1 + r] = scale;
            }
            *self.cache.borrow_mut() = Some(Eig { values: values.to_vec(), vectors, right_scaling });
        }
        let guard = self.cache.borrow();
        Ok(f(guard.as_ref().unwrap()))
    }

    /// Solves the interpolation system for the right-hand side `rhs` (length `npt + n + 1`); the flag
    /// reports an (effectively) singular system.
    fn solve(&self, rhs: &[f64]) -> Result<(V, bool), Stop> {
        self.with_eig(|e| {
            let scaled_rhs: V = rhs.iter().zip(&e.right_scaling).map(|(r, s)| r * s).collect();
            if scaled_rhs.iter().any(|v| !v.is_finite()) {
                return Err(Stop::LinAlg);
            }
            let dim = rhs.len();
            let mut out = vec![0.0; dim];
            let mut ill = false;
            for (lam, vec) in e.values.iter().zip(&e.vectors) {
                if lam.abs() > EPS {
                    let c = dot(vec, &scaled_rhs) / lam;
                    axpy(&mut out, c, vec);
                } else {
                    ill = true;
                }
            }
            for (o, s) in out.iter_mut().zip(&e.right_scaling) {
                *o *= s;
            }
            Ok((out, ill))
        })?
    }
}

#[derive(Clone)]
struct Quad {
    c: f64,
    g: V,
    /// Coefficients of the implicit part of the Hessian, `Σ ih[k] xpt_k xpt_kᵀ`.
    ih: V,
    /// The explicit part of the Hessian.
    eh: M,
}

impl Quad {
    fn from_values(ip: &Interp, values: &[f64]) -> Result<Quad, Stop> {
        let (c, g, ih, _) = Quad::model(ip, values)?;
        Ok(Quad { c, g, ih, eh: vec![vec![0.0; ip.n]; ip.n] })
    }

    fn model(ip: &Interp, values: &[f64]) -> Result<(f64, V, V, bool), Stop> {
        let (n, npt) = (ip.n, ip.npt());
        let mut rhs = values.to_vec();
        rhs.extend(std::iter::repeat_n(0.0, n + 1));
        let (x, ill) = ip.solve(&rhs)?;
        Ok((x[npt], x[npt + 1..].to_vec(), x[..npt].to_vec(), ill))
    }

    fn value(&self, x: &[f64], ip: &Interp) -> f64 {
        let d = sub(x, &ip.x_base);
        let implicit: f64 = ip.xpt.iter().zip(&self.ih).map(|(p, h)| h * dot(p, &d).powi(2)).sum();
        let explicit = dot(&d, &matvec(&self.eh, &d));
        self.c + dot(&self.g, &d) + 0.5 * (implicit + explicit)
    }

    fn hess_prod(&self, v: &[f64], ip: &Interp) -> V {
        let mut out = matvec(&self.eh, v);
        for (p, h) in ip.xpt.iter().zip(&self.ih) {
            axpy(&mut out, h * dot(p, v), p);
        }
        out
    }

    fn grad(&self, x: &[f64], ip: &Interp) -> V {
        let d = sub(x, &ip.x_base);
        add(&self.g, &self.hess_prod(&d, ip))
    }

    fn curv(&self, v: &[f64], ip: &Interp) -> f64 {
        dot(v, &matvec(&self.eh, v)) + ip.xpt.iter().zip(&self.ih).map(|(p, h)| h * dot(p, v).powi(2)).sum::<f64>()
    }

    /// The change of the model when point `k_new` (previously in direction `dir_old`) is replaced and the
    /// values change by `values_diff`; the interpolation set already holds the new point.
    fn update(&mut self, ip: &Interp, k_new: usize, dir_old: &[f64], values_diff: &[f64]) -> Result<bool, Stop> {
        let n = ip.n;
        for i in 0..n {
            for j in 0..n {
                self.eh[i][j] += self.ih[k_new] * dir_old[i] * dir_old[j];
            }
        }
        self.ih[k_new] = 0.0;
        let (c, g, ih, ill) = Quad::model(ip, values_diff)?;
        self.c += c;
        axpy(&mut self.g, 1.0, &g);
        axpy(&mut self.ih, 1.0, &ih);
        Ok(ill)
    }

    fn shift_x_base(&mut self, ip: &Interp, new_base: &[f64]) {
        let n = ip.n;
        self.c = self.value(new_base, ip);
        self.g = self.grad(new_base, ip);
        let shift = sub(new_base, &ip.x_base);
        let mut w = vec![0.0; n];
        for (p, h) in ip.xpt.iter().zip(&self.ih) {
            for i in 0..n {
                w[i] += h * (p[i] - 0.5 * shift[i]);
            }
        }
        for i in 0..n {
            for j in 0..n {
                self.eh[i][j] += shift[i] * w[j] + w[i] * shift[j];
            }
        }
    }
}

struct Models {
    ip: Interp,
    fun_val: V,
    /// `cub_val[k]` is the vector of inequality values at point `k`.
    cub_val: Vec<V>,
    ceq_val: Vec<V>,
    fun: Quad,
    cub: Vec<Quad>,
    ceq: Vec<Quad>,
}

impl Models {
    fn m_ub(&self) -> usize {
        self.cub.len()
    }

    fn m_eq(&self) -> usize {
        self.ceq.len()
    }

    fn cub_at(&self, x: &[f64]) -> V {
        self.cub.iter().map(|q| q.value(x, &self.ip)).collect()
    }

    fn ceq_at(&self, x: &[f64]) -> V {
        self.ceq.iter().map(|q| q.value(x, &self.ip)).collect()
    }

    fn reset(&mut self) -> Result<(), Stop> {
        self.fun = Quad::from_values(&self.ip, &self.fun_val)?;
        for i in 0..self.cub.len() {
            let col: V = self.cub_val.iter().map(|r| r[i]).collect();
            self.cub[i] = Quad::from_values(&self.ip, &col)?;
        }
        for i in 0..self.ceq.len() {
            let col: V = self.ceq_val.iter().map(|r| r[i]).collect();
            self.ceq[i] = Quad::from_values(&self.ip, &col)?;
        }
        Ok(())
    }

    fn update_interpolation(&mut self, k_new: usize, x_new: &[f64], fun_val: f64, cub_val: &[f64], ceq_val: &[f64]) -> Result<bool, Stop> {
        let npt = self.ip.npt();
        let mut fun_diff = vec![0.0; npt];
        fun_diff[k_new] = fun_val - self.fun.value(x_new, &self.ip);
        let cub_old = self.cub_at(x_new);
        let ceq_old = self.ceq_at(x_new);
        self.fun_val[k_new] = fun_val;
        self.cub_val[k_new] = cub_val.to_vec();
        self.ceq_val[k_new] = ceq_val.to_vec();
        let dir_old = self.ip.xpt[k_new].clone();
        self.ip.xpt[k_new] = sub(x_new, &self.ip.x_base);
        self.ip.invalidate();
        let mut ill = self.fun.update(&self.ip, k_new, &dir_old, &fun_diff)?;
        for i in 0..self.cub.len() {
            let mut d = vec![0.0; npt];
            d[k_new] = cub_val[i] - cub_old[i];
            let u = self.cub[i].update(&self.ip, k_new, &dir_old, &d)?;
            ill = ill || u;
        }
        for i in 0..self.ceq.len() {
            let mut d = vec![0.0; npt];
            d[k_new] = ceq_val[i] - ceq_old[i];
            let u = self.ceq[i].update(&self.ip, k_new, &dir_old, &d)?;
            ill = ill || u;
        }
        Ok(ill)
    }

    /// The determinants (Lagrange-polynomial based) used to choose the point to drop: for `k_new = None` all
    /// of them, otherwise only the one of that point.
    fn determinants(&self, x_new: &[f64], k_new: Option<usize>) -> Result<V, Stop> {
        let (n, npt) = (self.ip.n, self.ip.npt());
        let shift = sub(x_new, &self.ip.x_base);
        let mut new_col = vec![0.0; npt + n + 1];
        for k in 0..npt {
            new_col[k] = 0.5 * dot(&self.ip.xpt[k], &shift).powi(2);
        }
        new_col[npt] = 1.0;
        new_col[npt + 1..].copy_from_slice(&shift);
        let (inv_new_col, _) = self.ip.solve(&new_col)?;
        let beta = 0.5 * dot(&shift, &shift).powi(2) - dot(&new_col, &inv_new_col);
        let coord = |k: usize| -> Result<f64, Stop> {
            let mut e = vec![0.0; npt + n + 1];
            e[k] = 1.0;
            Ok(self.ip.solve(&e)?.0[k])
        };
        match k_new {
            None => (0..npt).map(|k| Ok(coord(k)? * beta + inv_new_col[k].powi(2))).collect(),
            Some(k) => Ok(vec![coord(k)? * beta + inv_new_col[k].powi(2)]),
        }
    }

    fn shift_x_base(&mut self, new_base: &[f64]) {
        let ip = &self.ip;
        self.fun.shift_x_base(ip, new_base);
        for q in self.cub.iter_mut().chain(self.ceq.iter_mut()) {
            q.shift_x_base(ip, new_base);
        }
        let shift = sub(new_base, &self.ip.x_base);
        self.ip.x_base = add(&self.ip.x_base, &shift);
        for p in self.ip.xpt.iter_mut() {
            *p = sub(p, &shift);
        }
        self.ip.invalidate();
    }
}

// ---------------------------------------------------------------------------------------------
// The problem as the framework sees it
// ---------------------------------------------------------------------------------------------

type Callback<'a> = Box<dyn FnMut(&[f64]) -> bool + 'a>;

/// A callback for [`cobyqa_with`]: it receives the best point and returns `true` to stop.
pub type StopCallback<'a> = &'a mut dyn FnMut(&[f64]) -> bool;

struct Pb<'a, P: ConstrainedProblem> {
    p: &'a P,
    lin: &'a Lin,
    x0: V,
    n_eval: usize,
    feasibility_tol: f64,
    // The filter of non-dominated evaluations (for the result).
    fun_filter: V,
    maxcv_filter: V,
    x_filter: Vec<V>,
    filter_size: usize,
    store_history: bool,
    history_size: usize,
    fun_history: V,
    maxcv_history: V,
    callback: Option<Callback<'a>>,
}

/// The linear constraints of the reduced problem.
#[derive(Clone, Debug, Default)]
struct Lin {
    a_ub: Vec<V>,
    b_ub: V,
    a_eq: Vec<V>,
    b_eq: V,
}

/// The violations of every constraint (linear and nonlinear) at `x`.
fn violation_vec(lin: &Lin, x: &[f64], cub: &[f64], ceq: &[f64]) -> V {
    let mut v: V = lin.a_ub.iter().zip(&lin.b_ub).map(|(r, b)| (dot(r, x) - b).max(0.0)).collect();
    v.extend(lin.a_eq.iter().zip(&lin.b_eq).map(|(r, b)| (dot(r, x) - b).abs()));
    v.extend(cub.iter().map(|c| c.max(0.0)));
    v.extend(ceq.iter().map(|c| c.abs()));
    v
}

fn maxcv_of(lin: &Lin, x: &[f64], cub: &[f64], ceq: &[f64]) -> f64 {
    violation_vec(lin, x, cub, ceq).into_iter().fold(0.0, f64::max)
}

impl<P: ConstrainedProblem> Pb<'_, P> {
    fn eval(&mut self, x: &[f64], penalty: f64) -> Result<(f64, V, V), Stop> {
        let f = self.p.objective(x);
        let cub = self.p.inequalities(x);
        let ceq = self.p.equalities(x);
        self.n_eval += 1;
        let maxcv = maxcv_of(self.lin, x, &cub, &ceq);
        if self.store_history {
            self.fun_history.push(f);
            self.maxcv_history.push(maxcv);
            if self.fun_history.len() > self.history_size {
                self.fun_history.remove(0);
                self.maxcv_history.remove(0);
            }
        }
        let include = if f.is_nan() && maxcv.is_nan() {
            self.fun_filter.is_empty()
        } else if f.is_nan() {
            self.fun_filter.iter().zip(&self.maxcv_filter).all(|(ff, mf)| (ff.is_nan() && maxcv < *mf) || mf.is_nan())
        } else if maxcv.is_nan() {
            self.fun_filter.iter().zip(&self.maxcv_filter).all(|(ff, mf)| (mf.is_nan() && f < *ff) || ff.is_nan())
        } else {
            self.fun_filter.iter().zip(&self.maxcv_filter).all(|(ff, mf)| f < *ff || maxcv < *mf)
        };
        if include {
            self.fun_filter.push(f);
            self.maxcv_filter.push(maxcv);
            self.x_filter.push(x.to_vec());
            let last = self.fun_filter.len() - 1;
            for k in (0..last).rev() {
                let remove = if f.is_nan() {
                    self.fun_filter[k].is_nan()
                } else if maxcv.is_nan() {
                    self.maxcv_filter[k].is_nan()
                } else {
                    self.fun_filter[k].is_nan() || self.maxcv_filter[k].is_nan() || (f <= self.fun_filter[k] && maxcv <= self.maxcv_filter[k])
                };
                if remove {
                    self.fun_filter.remove(k);
                    self.maxcv_filter.remove(k);
                    self.x_filter.remove(k);
                }
            }
            if self.fun_filter.len() > self.filter_size {
                self.fun_filter.remove(0);
                self.maxcv_filter.remove(0);
                self.x_filter.remove(0);
            }
        }
        if self.callback.is_some() {
            let (xb, _, _) = self.best_eval(penalty);
            if self.callback.as_mut().is_some_and(|cb| cb(&xb)) {
                return Err(Stop::Callback);
            }
        }
        let clipf = |v: f64| if v.is_nan() { BARRIER } else { v.clamp(-BARRIER, BARRIER) };
        Ok((clipf(f), cub.iter().map(|&v| clipf(v)).collect(), ceq.iter().map(|&v| clipf(v)).collect()))
    }

    fn best_eval(&mut self, penalty: f64) -> (V, f64, f64) {
        if self.fun_filter.is_empty() {
            let x0 = self.x0.clone();
            let _ = self.eval(&x0, 0.0);
        }
        let ff = &self.fun_filter;
        let mf = &self.maxcv_filter;
        let finite: Vec<bool> = mf.iter().map(|v| v.is_finite()).collect();
        let nanmin = |v: &[f64]| v.iter().cloned().filter(|x| !x.is_nan()).fold(f64::INFINITY, f64::min);
        let last = |idx: &[usize]| *idx.last().unwrap();
        let i;
        if finite.iter().any(|&b| b) {
            let feasible: Vec<bool> = mf.iter().map(|v| *v <= self.feasibility_tol).collect();
            let feas_idx: Vec<usize> = (0..ff.len()).filter(|&k| feasible[k]).collect();
            if !feas_idx.is_empty() && feas_idx.iter().any(|&k| !ff[k].is_nan()) {
                let fmin = nanmin(&feas_idx.iter().map(|&k| ff[k]).collect::<Vec<_>>());
                let mut idx: Vec<usize> = feas_idx.iter().cloned().filter(|&k| ff[k] <= fmin).collect();
                if idx.len() > 1 {
                    let cmin = idx.iter().map(|&k| mf[k]).fold(f64::INFINITY, f64::min);
                    idx.retain(|&k| mf[k] <= cmin);
                }
                i = last(&idx);
            } else if !feas_idx.is_empty() {
                i = last(&feas_idx);
            } else {
                let merit: V = (0..ff.len()).map(|k| if finite[k] { ff[k] + penalty * mf[k] } else { f64::NAN }).collect();
                if merit.iter().all(|v| v.is_nan()) {
                    let mmin = nanmin(mf);
                    let idx: Vec<usize> = (0..ff.len()).filter(|&k| mf[k] <= mmin).collect();
                    i = last(&idx);
                } else {
                    let mmin = nanmin(&merit);
                    let mut idx: Vec<usize> = (0..ff.len()).filter(|&k| merit[k] <= mmin).collect();
                    if idx.len() > 1 {
                        let cmin = idx.iter().map(|&k| mf[k]).fold(f64::INFINITY, f64::min);
                        idx.retain(|&k| mf[k] <= cmin);
                    }
                    if idx.len() > 1 {
                        let fmin = idx.iter().map(|&k| ff[k]).fold(f64::INFINITY, f64::min);
                        idx.retain(|&k| ff[k] <= fmin);
                    }
                    i = last(&idx);
                }
            }
        } else if !ff.iter().all(|v| v.is_nan()) {
            let fmin = nanmin(ff);
            let idx: Vec<usize> = (0..ff.len()).filter(|&k| ff[k] <= fmin).collect();
            i = last(&idx);
        } else {
            i = ff.len() - 1;
        }
        (self.x_filter[i].clone(), ff[i], mf[i])
    }
}

// ---------------------------------------------------------------------------------------------
// The trust-region framework
// ---------------------------------------------------------------------------------------------

struct Tr {
    n: usize,
    xl: V,
    xu: V,
    constrained: bool,
    nonlinear: bool,
    c: CobyqaConstants,
    lin: Lin,
    models: Models,
    penalty: f64,
    best_index: usize,
    lm_ub: V,
    lm_eq: V,
    lm_lin_ub: V,
    lm_lin_eq: V,
    resolution: f64,
    radius: f64,
}

impl Tr {
    fn x_best(&self) -> V {
        self.models.ip.point(self.best_index)
    }

    fn fun_best(&self) -> f64 {
        self.models.fun_val[self.best_index]
    }

    fn cub_best(&self) -> &V {
        &self.models.cub_val[self.best_index]
    }

    fn ceq_best(&self) -> &V {
        &self.models.ceq_val[self.best_index]
    }

    fn set_radius(&mut self, r: f64) {
        self.radius = r;
        if self.radius <= self.c.decrease_radius_threshold * self.resolution {
            self.radius = self.resolution;
        }
    }

    fn lag_hess_prod(&self, v: &[f64]) -> V {
        let ip = &self.models.ip;
        let mut out = self.models.fun.hess_prod(v, ip);
        for (q, l) in self.models.cub.iter().zip(&self.lm_ub) {
            axpy(&mut out, *l, &q.hess_prod(v, ip));
        }
        for (q, l) in self.models.ceq.iter().zip(&self.lm_eq) {
            axpy(&mut out, *l, &q.hess_prod(v, ip));
        }
        out
    }

    fn sqp_fun(&self, step: &[f64]) -> f64 {
        let xb = self.x_best();
        let g = self.models.fun.grad(&xb, &self.models.ip);
        dot(step, &add(&g, &scaled(&self.lag_hess_prod(step), 0.5)))
    }

    fn sqp_cub(&self, step: &[f64]) -> V {
        let xb = self.x_best();
        let ip = &self.models.ip;
        self.models.cub.iter().map(|q| q.value(&xb, ip) + dot(&q.grad(&xb, ip), step)).collect()
    }

    fn sqp_ceq(&self, step: &[f64]) -> V {
        let xb = self.x_best();
        let ip = &self.models.ip;
        self.models.ceq.iter().map(|q| q.value(&xb, ip) + dot(&q.grad(&xb, ip), step)).collect()
    }

    fn merit_vals(&self, x: &[f64], fun_val: f64, cub: &[f64], ceq: &[f64]) -> f64 {
        let mut m = fun_val;
        if self.penalty > 0.0 {
            let c = violation_vec(&self.lin, x, cub, ceq);
            if c.iter().any(|&v| v != 0.0) {
                m += self.penalty * norm(&c);
            }
        }
        m
    }

    /// The linearised constraints at `x_best`: `aub s ≤ bub`, `aeq s = beq`.
    fn linearizations(&self) -> (Vec<V>, V, Vec<V>, V) {
        let xb = self.x_best();
        let ip = &self.models.ip;
        let mut aub: Vec<V> = self.lin.a_ub.clone();
        let mut bub: V = self.lin.a_ub.iter().zip(&self.lin.b_ub).map(|(r, b)| b - dot(r, &xb)).collect();
        aub.extend(self.models.cub.iter().map(|q| q.grad(&xb, ip)));
        bub.extend(self.models.cub.iter().map(|q| -q.value(&xb, ip)));
        let mut aeq: Vec<V> = self.lin.a_eq.clone();
        let mut beq: V = self.lin.a_eq.iter().zip(&self.lin.b_eq).map(|(r, b)| b - dot(r, &xb)).collect();
        aeq.extend(self.models.ceq.iter().map(|q| q.grad(&xb, ip)));
        beq.extend(self.models.ceq.iter().map(|q| -q.value(&xb, ip)));
        (aub, bub, aeq, beq)
    }

    fn trust_region_step(&self) -> (V, V) {
        let (aub, mut bub, aeq, beq) = self.linearizations();
        let xb = self.x_best();
        let mut xl = sub(&self.xl, &xb);
        let mut xu = sub(&self.xu, &xb);
        let radius = self.c.byrd_omojokun_factor * self.radius;
        let ns = normal_step(&aub, &bub, &aeq, &beq, &xl, &xu, radius, self.c.improve_tcg);
        let radius = (self.radius * self.radius - dot(&ns, &ns)).max(0.0).sqrt();
        xl = sub(&xl, &ns);
        xu = sub(&xu, &ns);
        for (b, r) in bub.iter_mut().zip(&aub) {
            *b = (*b - dot(r, &ns)).max(0.0);
        }
        let g_best = add(&self.models.fun.grad(&xb, &self.models.ip), &self.lag_hess_prod(&ns));
        let hp = |v: &[f64]| self.lag_hess_prod(v);
        let ts = if !self.constrained { tangential_bound(&g_best, &hp, &xl, &xu, radius, self.c.improve_tcg) } else { tangential_constrained(&g_best, &hp, &xl, &xu, &aub, &bub, &aeq, radius, self.c.improve_tcg) };
        (ns, ts)
    }

    fn geometry_step(&self, k_new: usize) -> Result<V, Stop> {
        let ip = &self.models.ip;
        let npt = ip.npt();
        let mut coord = vec![0.0; npt];
        coord[k_new] = 1.0;
        let lag = Quad::from_values(ip, &coord)?;
        let xb = self.x_best();
        let g_lag = lag.grad(&xb, ip);
        let xl = sub(&self.xl, &xb);
        let xu = sub(&self.xu, &xb);
        let curv = |v: &[f64]| lag.curv(v, ip);
        let mut step = cauchy_geometry(0.0, &g_lag, &curv, &xl, &xu, self.radius);
        let mut sigma = self.models.determinants(&add(&xb, &step), Some(k_new))?[0];
        // The directions from the best point to the other interpolation points.
        let dirs: Vec<V> = (0..npt).filter(|&k| k != self.best_index).map(|k| sub(&ip.xpt[k], &ip.xpt[self.best_index])).collect();
        // SciPy swaps the columns 0 and best_index before dropping the first: the best point's slot is
        // taken by point 0.
        let dirs: Vec<V> = if self.best_index == 0 {
            dirs
        } else {
            let mut order: Vec<usize> = (0..npt).collect();
            order.swap(0, self.best_index);
            order[1..].iter().map(|&k| sub(&ip.xpt[k], &ip.xpt[self.best_index])).collect()
        };
        let step_alt = spider_geometry(0.0, &g_lag, &curv, &dirs, &xl, &xu, self.radius);
        let sigma_alt = self.models.determinants(&add(&xb, &step_alt), Some(k_new))?[0];
        if sigma_alt.abs() > sigma.abs() {
            step = step_alt;
            sigma = sigma_alt;
        }
        if self.constrained {
            let (aub, bub, aeq, beq) = self.linearizations();
            let n = self.n;
            let tol_bd = get_arrays_tol(&[&xl, &xu]);
            let tol_ub = get_arrays_tol(&[&bub]);
            let free_xl: Vec<bool> = xl.iter().map(|&v| v <= -tol_bd).collect();
            let free_xu: Vec<bool> = xu.iter().map(|&v| v >= tol_bd).collect();
            let free_ub: Vec<bool> = bub.iter().map(|&v| v >= tol_ub).collect();
            let (n_act, q) = qr_tangential(&aub, &aeq, &free_xl, &free_xu, &free_ub);
            let g_proj = project_free(&q, n_act, &g_lag);
            let norm_proj = norm(&g_proj);
            if 0 < n_act && n_act < n && norm_proj > TINY * self.radius {
                let mut step_alt = scaled(&g_proj, self.radius / norm_proj);
                if lag.curv(&step_alt, ip) < 0.0 {
                    step_alt = step_alt.iter().map(|v| -v).collect();
                }
                let cbd_max = (0..n).map(|i| (xl[i] - step_alt[i]).max(step_alt[i] - xu[i])).fold(0.0f64, f64::max);
                let cub_max = (0..aub.len()).map(|i| dot(&aub[i], &step_alt) - bub[i]).fold(0.0f64, f64::max);
                let ceq_max = (0..aeq.len()).map(|i| (dot(&aeq[i], &step_alt) - beq[i]).abs()).fold(0.0f64, f64::max);
                let maxcv_val = cbd_max.max(cub_max).max(ceq_max);
                let mut tol = 0.0f64;
                for i in 0..n {
                    if !free_xl[i] || !free_xu[i] {
                        tol = tol.max(step_alt[i].abs());
                    }
                }
                for (i, r) in aub.iter().enumerate() {
                    if !free_ub[i] {
                        tol = tol.max(dot(r, &step_alt).abs());
                    }
                }
                let tol = (10.0 * tol).min(0.01 * norm(&step_alt));
                if maxcv_val <= tol {
                    let sigma_alt = self.models.determinants(&add(&xb, &step_alt), Some(k_new))?[0];
                    if sigma_alt.abs() >= 0.1 * sigma.abs() {
                        step = clip(&step_alt, &xl, &xu);
                    }
                }
            }
        }
        Ok(step)
    }

    fn second_order_correction(&self, step: &[f64]) -> V {
        let (aub, bub, aeq, beq) = self.linearizations();
        let xb = self.x_best();
        let xl = sub(&self.xl, &xb);
        let xu = sub(&self.xu, &xb);
        normal_step(&aub, &bub, &aeq, &beq, &xl, &xu, norm(step), self.c.improve_tcg)
    }

    fn reduction_ratio(&self, step: &[f64], fun_val: f64, cub: &[f64], ceq: &[f64]) -> f64 {
        let xb = self.x_best();
        let xn = add(&xb, step);
        let merit_old = self.merit_vals(&xb, self.fun_best(), self.cub_best(), self.ceq_best());
        let merit_new = self.merit_vals(&xn, fun_val, cub, ceq);
        let merit_model_old = self.merit_vals(&xb, 0.0, &self.models.cub_at(&xb), &self.models.ceq_at(&xb));
        let merit_model_new = self.merit_vals(&xn, self.sqp_fun(step), &self.sqp_cub(step), &self.sqp_ceq(step));
        if (merit_model_old - merit_model_new).abs() > TINY * (merit_old - merit_new).abs() { (merit_old - merit_new) / (merit_model_old - merit_model_new).abs() } else { -1.0 }
    }

    /// Raises the penalty if the step would otherwise not be a descent step of the merit function; returns
    /// whether the best point stayed the same.
    fn increase_penalty(&mut self, step: &[f64]) -> bool {
        let (aub, bub, aeq, beq) = self.linearizations();
        let before: f64 = bub.iter().map(|v| (-v).max(0.0).powi(2)).sum::<f64>() + beq.iter().map(|v| v * v).sum::<f64>();
        let after: f64 = aub.iter().zip(&bub).map(|(r, b)| (dot(r, step) - b).max(0.0).powi(2)).sum::<f64>() + aeq.iter().zip(&beq).map(|(r, b)| (dot(r, step) - b).powi(2)).sum::<f64>();
        let viol_diff = (before.sqrt() - after.sqrt()).max(0.0);
        let sqp_val = self.sqp_fun(step);
        let mut threshold = (self.lm_lin_ub.iter().chain(&self.lm_lin_eq).chain(&self.lm_ub).chain(&self.lm_eq).map(|v| v * v).sum::<f64>()).sqrt();
        if viol_diff.abs() > TINY * sqp_val.abs() {
            threshold = threshold.max(sqp_val / viol_diff);
        }
        let best_save = self.best_index;
        if self.penalty <= self.c.penalty_increase_threshold * threshold {
            self.penalty = (self.c.penalty_increase_factor * threshold).max(1.0);
            self.set_best_index();
        }
        best_save == self.best_index
    }

    fn decrease_penalty(&mut self) {
        self.penalty = self.penalty.min(self.low_penalty());
        self.set_best_index();
    }

    fn set_best_index(&mut self) {
        let m = &self.models;
        let mut best = self.best_index;
        let mut m_best = self.merit_vals(&m.ip.point(best), m.fun_val[best], &m.cub_val[best], &m.ceq_val[best]);
        let mut r_best = maxcv_of(&self.lin, &m.ip.point(best), &m.cub_val[best], &m.ceq_val[best]);
        let tol = 10.0 * EPS * (m.ip.n.max(m.ip.npt()) as f64) * m_best.abs().max(1.0);
        for k in 0..m.ip.npt() {
            if k != self.best_index {
                let xk = m.ip.point(k);
                let m_val = self.merit_vals(&xk, m.fun_val[k], &m.cub_val[k], &m.ceq_val[k]);
                let r_val = maxcv_of(&self.lin, &xk, &m.cub_val[k], &m.ceq_val[k]);
                if m_val < m_best || (m_val < m_best + tol && r_val < r_best) {
                    best = k;
                    m_best = m_val;
                    r_best = r_val;
                }
            }
        }
        self.best_index = best;
    }

    fn index_to_remove(&self, x_new: Option<&[f64]>) -> Result<(usize, f64), Stop> {
        let ip = &self.models.ip;
        let npt = ip.npt();
        let dist_sq: V = (0..npt).map(|k| sub(&ip.xpt[k], &ip.xpt[self.best_index]).iter().map(|v| v * v).sum()).collect();
        let (sigma, weights): (V, V) = match x_new {
            None => (vec![1.0; npt], dist_sq.clone()),
            Some(x) => {
                let sigma = self.models.determinants(x, None)?;
                let scale = (self.c.low_radius_factor * self.radius).max(self.resolution);
                let mut w: V = dist_sq.iter().map(|d| (d / (scale * scale)).max(1.0).powi(3)).collect();
                w[self.best_index] = -1.0;
                (sigma, w)
            }
        };
        let prod: V = (0..npt).map(|k| weights[k] * sigma[k].abs()).collect();
        let k_max = argmax_all(&prod)[0];
        Ok((k_max, dist_sq[k_max].sqrt()))
    }

    fn update_radius(&mut self, step: &[f64], ratio: f64) {
        let s_norm = norm(step);
        if ratio <= self.c.low_ratio {
            self.set_radius(self.c.decrease_radius_factor * self.radius);
        } else if ratio <= self.c.high_ratio {
            self.set_radius((self.c.decrease_radius_factor * self.radius).max(s_norm));
        } else {
            self.set_radius((self.c.increase_radius_factor * self.radius).min((self.c.decrease_radius_factor * self.radius).max(self.c.increase_radius_threshold * s_norm)));
        }
    }

    fn enhance_resolution(&mut self, rhoend: f64) {
        if self.c.large_resolution_threshold * rhoend < self.resolution {
            self.resolution *= self.c.decrease_resolution_factor;
        } else if self.c.moderate_resolution_threshold * rhoend < self.resolution {
            self.resolution = (self.resolution * rhoend).sqrt();
        } else {
            self.resolution = rhoend;
        }
        self.radius = (self.c.decrease_radius_factor * self.radius).max(self.resolution);
    }

    fn set_multipliers(&mut self, x: &[f64]) {
        let ip = &self.models.ip;
        let n = self.n;
        let incl_lin_ub: Vec<bool> = self.lin.a_ub.iter().zip(&self.lin.b_ub).map(|(r, b)| dot(r, x) >= *b).collect();
        let incl_ub: Vec<bool> = self.cub_best().iter().map(|&v| v >= 0.0).collect();
        let incl_xl: Vec<bool> = (0..n).map(|i| self.xl[i] >= x[i]).collect();
        let incl_xu: Vec<bool> = (0..n).map(|i| self.xu[i] <= x[i]).collect();
        let m_lin_act = incl_lin_ub.iter().filter(|&&b| b).count();
        let m_ub_act = incl_ub.iter().filter(|&&b| b).count();
        let m_lin_eq = self.lin.a_eq.len();
        if m_lin_act + m_ub_act + m_lin_eq + self.models.m_eq() == 0 {
            return;
        }
        // Rows: the equalities (free multipliers) first, then the active bounds and inequalities (≥ 0).
        let mut rows: Vec<V> = self.lin.a_eq.clone();
        rows.extend(self.models.ceq.iter().map(|q| q.grad(x, ip)));
        let n_free = rows.len();
        let unit = |i: usize, s: f64| {
            let mut e = vec![0.0; n];
            e[i] = s;
            e
        };
        for i in 0..n {
            if incl_xl[i] {
                rows.push(unit(i, -1.0));
            }
        }
        for i in 0..n {
            if incl_xu[i] {
                rows.push(unit(i, 1.0));
            }
        }
        let n_bd = rows.len() - n_free;
        for (r, inc) in self.lin.a_ub.iter().zip(&incl_lin_ub) {
            if *inc {
                rows.push(r.clone());
            }
        }
        for (q, inc) in self.models.cub.iter().zip(&incl_ub) {
            if *inc {
                rows.push(q.grad(x, ip));
            }
        }
        let g = self.models.fun.grad(x, ip);
        // min ‖Cᵀy + g‖² subject to y ≥ 0 beyond the free ones: ½ yᵀ(2CCᵀ)y + 2(Cg)ᵀy.
        let k = rows.len();
        let mut mm: M = (0..k).map(|i| (0..k).map(|j| 2.0 * dot(&rows[i], &rows[j])).collect()).collect();
        let trace: f64 = (0..k).map(|i| mm[i][i]).sum::<f64>().max(1.0);
        for i in 0..k {
            mm[i][i] += 1e-13 * trace / k as f64;
        }
        let qq: V = rows.iter().map(|r| 2.0 * dot(r, &g)).collect();
        let Some(y) = bound_constrained_qp(&mm, &qq, n_free) else { return };
        let mut pos = n_free + n_bd;
        for (i, inc) in incl_lin_ub.iter().enumerate() {
            if *inc {
                self.lm_lin_ub[i] = y[pos];
                pos += 1;
            } else {
                self.lm_lin_ub[i] = 0.0;
            }
        }
        for (i, inc) in incl_ub.iter().enumerate() {
            if *inc {
                self.lm_ub[i] = y[pos];
                pos += 1;
            } else {
                self.lm_ub[i] = 0.0;
            }
        }
        self.lm_lin_eq.copy_from_slice(&y[..m_lin_eq]);
        self.lm_eq.copy_from_slice(&y[m_lin_eq..n_free]);
    }

    fn low_penalty(&self) -> f64 {
        let m = &self.models;
        let npt = m.ip.npt();
        let (m_ub, m_eq) = (m.m_ub(), m.m_eq());
        let (l_ub, l_eq) = (self.lin.a_ub.len(), self.lin.a_eq.len());
        let ncol = l_ub + m_ub + 2 * l_eq + 2 * m_eq;
        if ncol == 0 {
            return 0.0;
        }
        // The columns: linear inequality residuals, nonlinear inequality values, then ± the linear and
        // nonlinear equality residuals.
        let points: Vec<V> = (0..npt).map(|k| m.ip.point(k)).collect();
        let col = |k: usize, c: usize| -> f64 {
            if c < l_ub {
                dot(&self.lin.a_ub[c], &points[k]) - self.lin.b_ub[c]
            } else if c < l_ub + m_ub {
                m.cub_val[k][c - l_ub]
            } else {
                let e = c - l_ub - m_ub;
                let (sign, e) = if e < l_eq + m_eq { (1.0, e) } else { (-1.0, e - l_eq - m_eq) };
                let v = if e < l_eq { dot(&self.lin.a_eq[e], &points[k]) - self.lin.b_eq[e] } else { m.ceq_val[k][e - l_eq] };
                sign * v
            }
        };
        let mut f_min = f64::INFINITY;
        let mut f_max = f64::NEG_INFINITY;
        for v in &m.fun_val {
            f_min = f_min.min(*v);
            f_max = f_max.max(*v);
        }
        let mut have = false;
        let mut c_diff = f64::INFINITY;
        for c in 0..ncol {
            let c_min = (0..npt).map(|k| col(k, c)).fold(f64::INFINITY, f64::min);
            let c_max = (0..npt).map(|k| col(k, c)).fold(f64::NEG_INFINITY, f64::max);
            if c_min < self.c.threshold_ratio_constraints * c_max {
                have = true;
                c_diff = c_diff.min(c_max - c_min.min(0.0));
            }
        }
        if !have {
            return 0.0;
        }
        if c_diff > TINY * (f_max - f_min) { (f_max - f_min) / c_diff } else { f64::INFINITY }
    }
}

// ---------------------------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------------------------

/// A problem with some variables fixed (equal bounds) and the rest scaled to the unit box when asked, seen as
/// a problem in the free, scaled variables: `x_orig[free] = shift + factor ∘ x`.
struct Reduced<'a, P: ConstrainedProblem> {
    p: &'a P,
    free: Vec<usize>,
    full: V,
    shift: V,
    factor: V,
}

impl<P: ConstrainedProblem> Reduced<'_, P> {
    fn expand(&self, x: &[f64]) -> V {
        let mut f = self.full.clone();
        for (k, &i) in self.free.iter().enumerate() {
            f[i] = self.shift[k] + self.factor[k] * x[k];
        }
        f
    }
}

impl<P: ConstrainedProblem> ConstrainedProblem for Reduced<'_, P> {
    fn objective(&self, x: &[f64]) -> f64 {
        self.p.objective(&self.expand(x))
    }
    fn equalities(&self, x: &[f64]) -> Vec<f64> {
        self.p.equalities(&self.expand(x))
    }
    fn inequalities(&self, x: &[f64]) -> Vec<f64> {
        self.p.inequalities(&self.expand(x))
    }
}

fn build_result<P: ConstrainedProblem>(pb: &mut Pb<P>, penalty: f64, success: bool, status: CobyqaStatus, nit: usize, feas_tol: f64, full: &dyn Fn(&[f64]) -> V) -> CobyqaResult {
    let (x, fun, maxcv) = pb.best_eval(penalty);
    let mut ok = success && fun.is_finite() && maxcv.is_finite();
    if status != CobyqaStatus::TargetReached {
        ok = ok && maxcv <= feas_tol;
    }
    CobyqaResult { x: full(&x), fun, maxcv, nfev: pb.n_eval, nit, success: ok, status, fun_history: pb.fun_history.clone(), maxcv_history: pb.maxcv_history.clone() }
}

// ANCHOR: cobyqa
/// Minimises `problem.objective` subject to the bounds `lower ≤ x ≤ upper` (`None`: unbounded) and to the
/// problem's `inequalities(x) ≤ 0` and `equalities(x) = 0`, without derivatives, by COBYQA (SciPy's
/// `minimize(method='COBYQA')`). The gradient and Jacobian methods of [`ConstrainedProblem`] are never
/// called. See [`cobyqa_with`] for linear constraints and a callback.
pub fn cobyqa<P: ConstrainedProblem>(problem: &P, x0: Vec<f64>, lower: Option<&[f64]>, upper: Option<&[f64]>, options: CobyqaOptions) -> Result<CobyqaResult, ErrorsJSL> {
    cobyqa_with(problem, x0, lower, upper, None, options, None)
}

/// [`cobyqa`] with linear constraints, which are kept exact (their linearisations are the constraints
/// themselves, and they count in the merit function and the multipliers) instead of being modelled, and a
/// callback that receives the best point after every evaluation and stops the run by returning `true`
/// (status [`CobyqaStatus::CallbackStop`], a success).
pub fn cobyqa_with<P: ConstrainedProblem>(
    problem: &P,
    x0: Vec<f64>,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    linear: Option<&LinearConstraints>,
    options: CobyqaOptions,
    callback: Option<StopCallback<'_>>,
) -> Result<CobyqaResult, ErrorsJSL> {
    let n_orig = x0.len();
    if n_orig == 0 {
        return Err(ErrorsJSL::Misconfiguration("Initial parameters must be a non-empty vector."));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(ErrorsJSL::InvalidInputRange("the initial point must be finite"));
    }
    options.constants.validate()?;
    let xl_full: V = lower.map_or(vec![f64::NEG_INFINITY; n_orig], |l| l.iter().map(|v| if v.is_nan() { f64::NEG_INFINITY } else { *v }).collect());
    let xu_full: V = upper.map_or(vec![f64::INFINITY; n_orig], |u| u.iter().map(|v| if v.is_nan() { f64::INFINITY } else { *v }).collect());
    if xl_full.len() != n_orig || xu_full.len() != n_orig {
        return Err(ErrorsJSL::IncompatibleArraySizes((xl_full.len().min(xu_full.len()), n_orig)));
    }
    if !(options.rhobeg > 0.0 && options.rhoend >= 0.0 && options.rhobeg >= options.rhoend) {
        return Err(ErrorsJSL::InvalidInputRange("need rhobeg > 0 and 0 ≤ rhoend ≤ rhobeg"));
    }
    let lin_in = linear.cloned().unwrap_or_default();
    if lin_in.a_ub.len() != lin_in.b_ub.len() || lin_in.a_eq.len() != lin_in.b_eq.len() || lin_in.a_ub.iter().chain(&lin_in.a_eq).any(|r| r.len() != n_orig) {
        return Err(ErrorsJSL::InvalidInputRange("linear constraints need rows of the problem's dimension and one bound per row"));
    }
    let bounds_feasible = (0..n_orig).all(|i| xl_full[i] <= xu_full[i] && xl_full[i] < f64::INFINITY && xu_full[i] > f64::NEG_INFINITY);
    // Fixed variables are removed.
    let tol = get_arrays_tol(&[&xl_full, &xu_full]);
    let fixed: Vec<bool> = (0..n_orig).map(|i| xl_full[i] <= xu_full[i] && (xl_full[i] - xu_full[i]).abs() < tol).collect();
    let free: Vec<usize> = (0..n_orig).filter(|&i| !fixed[i]).collect();
    let mut full = x0.clone();
    for i in 0..n_orig {
        if fixed[i] {
            full[i] = (0.5 * (xl_full[i] + xu_full[i])).clamp(xl_full[i], xu_full[i]);
        }
    }
    let n = free.len();
    let mut xl: V = free.iter().map(|&i| xl_full[i]).collect();
    let mut xu: V = free.iter().map(|&i| xu_full[i]).collect();
    let mut x0r: V = free.iter().map(|&i| x0[i]).collect();
    if bounds_feasible {
        x0r = clip(&x0r, &xl, &xu);
    }
    // The linear constraints in the free variables (the fixed ones move to the right-hand side), then scaled.
    let reduce = |rows: &[V], rhs: &[f64]| -> (Vec<V>, V) {
        let a: Vec<V> = rows.iter().map(|r| free.iter().map(|&i| r[i]).collect()).collect();
        let b: V = rows.iter().zip(rhs).map(|(r, b)| b - (0..n_orig).filter(|&i| fixed[i]).map(|i| r[i] * full[i]).sum::<f64>()).collect();
        (a, b)
    };
    let (mut a_ub, mut b_ub) = reduce(&lin_in.a_ub, &lin_in.b_ub);
    let (mut a_eq, mut b_eq) = reduce(&lin_in.a_eq, &lin_in.b_eq);
    let scale = options.scale && bounds_feasible && n > 0 && xl.iter().chain(&xu).all(|v| v.is_finite());
    let (shift, factor): (V, V) = if scale { ((0..n).map(|i| 0.5 * (xu[i] + xl[i])).collect(), (0..n).map(|i| 0.5 * (xu[i] - xl[i])).collect()) } else { (vec![0.0; n], vec![1.0; n]) };
    if scale {
        for (rows, rhs) in [(&mut a_ub, &mut b_ub), (&mut a_eq, &mut b_eq)] {
            for (r, b) in rows.iter_mut().zip(rhs.iter_mut()) {
                *b -= dot(r, &shift);
                for (v, f) in r.iter_mut().zip(&factor) {
                    *v *= f;
                }
            }
        }
        x0r = (0..n).map(|i| (x0r[i] - shift[i]) / factor[i]).collect();
        xl = vec![-1.0; n];
        xu = vec![1.0; n];
    }
    let lin = Lin { a_ub, b_ub, a_eq, b_eq };
    let reduced = Reduced { p: problem, free: free.clone(), full: full.clone(), shift, factor };
    let expand = |x: &[f64]| reduced.expand(x);
    let probe_x0 = if n == 0 { vec![] } else { x0r.clone() };
    let (m_ub, m_eq) = (problem.inequalities(&expand(&probe_x0)).len(), problem.equalities(&expand(&probe_x0)).len());
    let reduced_ref = &reduced;
    let cb = callback.map(|f| Box::new(move |xr: &[f64]| f(&reduced_ref.expand(xr))) as Callback<'_>);
    let mut pb = Pb {
        p: &reduced,
        lin: &lin,
        x0: x0r.clone(),
        n_eval: 0,
        feasibility_tol: options.feasibility_tol,
        fun_filter: Vec::new(),
        maxcv_filter: Vec::new(),
        x_filter: Vec::new(),
        filter_size: options.filter_size.unwrap_or(usize::MAX).max(1),
        store_history: options.store_history,
        history_size: options.history_size.unwrap_or(usize::MAX).max(1),
        fun_history: Vec::new(),
        maxcv_history: Vec::new(),
        callback: cb,
    };
    if !bounds_feasible {
        return Ok(build_result(&mut pb, 0.0, false, CobyqaStatus::InfeasibleBounds, 0, options.feasibility_tol, &expand));
    }
    if n == 0 {
        let _ = pb.eval(&[], 0.0);
        return Ok(build_result(&mut pb, 0.0, true, CobyqaStatus::AllFixed, 0, options.feasibility_tol, &expand));
    }
    let npt = options.npt.unwrap_or(2 * n + 1);
    if npt == 0 || npt > (n + 1) * (n + 2) / 2 || npt < n + 1 {
        return Err(ErrorsJSL::InvalidInputRange("npt must be between n + 1 and (n + 1)(n + 2)/2"));
    }
    let max_eval = options.max_evaluations.unwrap_or((500 * n).max(npt + 1));
    let max_iter = options.max_iterations.unwrap_or(1000 * n);
    let (mut rhobeg, mut rhoend) = (options.rhobeg, options.rhoend);
    // The interpolation set.
    let max_radius = 0.5 * (0..n).map(|i| xu[i] - xl[i]).fold(f64::INFINITY, f64::min);
    if rhobeg > max_radius {
        rhobeg = max_radius;
        rhoend = rhoend.min(max_radius);
    }
    let mut x_base = x0r.clone();
    let very_close_xl: Vec<bool> = (0..n).map(|i| x_base[i] <= xl[i] + 0.5 * rhobeg).collect();
    for i in 0..n {
        if very_close_xl[i] {
            x_base[i] = xl[i];
        }
    }
    for i in 0..n {
        if xl[i] + 0.5 * rhobeg < x_base[i] && x_base[i] <= xl[i] + rhobeg {
            x_base[i] = (xl[i] + rhobeg).min(xu[i]);
        }
    }
    let very_close_xu: Vec<bool> = (0..n).map(|i| x_base[i] >= xu[i] - 0.5 * rhobeg).collect();
    for i in 0..n {
        if very_close_xu[i] {
            x_base[i] = xu[i];
        }
    }
    for i in 0..n {
        if x_base[i] < xu[i] - 0.5 * rhobeg && xu[i] - rhobeg <= x_base[i] {
            x_base[i] = (xu[i] - rhobeg).max(xl[i]);
        }
    }
    let mut xpt: Vec<V> = vec![vec![0.0; n]; npt];
    for k in 1..npt {
        if k <= n {
            xpt[k][k - 1] = if very_close_xu[k - 1] { -rhobeg } else { rhobeg };
        } else if k <= 2 * n {
            let i = k - n - 1;
            xpt[k][i] = if very_close_xl[i] {
                2.0 * rhobeg
            } else if very_close_xu[i] {
                -2.0 * rhobeg
            } else {
                -rhobeg
            };
        } else {
            let spread = (k - n - 1) / n;
            let k1 = k - (1 + spread) * n - 1;
            let k2 = (k1 + spread) % n;
            xpt[k][k1] = xpt[k1 + 1][k1];
            xpt[k][k2] = xpt[k2 + 1][k2];
        }
    }
    let ip = Interp { n, x_base, xpt, cache: RefCell::new(None) };
    // Evaluate the interpolation points.
    let mut fun_val = vec![f64::NAN; npt];
    let mut cub_val: Vec<V> = vec![vec![]; npt];
    let mut ceq_val: Vec<V> = vec![vec![]; npt];
    let finish = |pb: &mut Pb<Reduced<P>>, success: bool, status: CobyqaStatus, nit: usize, penalty: f64| build_result(pb, penalty, success, status, nit, options.feasibility_tol, &expand);
    let c = options.constants;
    for k in 0..npt {
        if pb.n_eval >= max_eval {
            return Ok(finish(&mut pb, false, CobyqaStatus::MaxIterations, 0, 0.0));
        }
        let x = ip.point(k);
        let (f, cub, ceq) = match pb.eval(&x, 0.0) {
            Ok(v) => v,
            Err(_) => return Ok(finish(&mut pb, true, CobyqaStatus::CallbackStop, 0, 0.0)),
        };
        fun_val[k] = f;
        cub_val[k] = cub;
        ceq_val[k] = ceq;
        if f <= options.target && maxcv_of(&lin, &x, &cub_val[k], &ceq_val[k]) <= options.feasibility_tol {
            return Ok(finish(&mut pb, true, CobyqaStatus::TargetReached, 0, 0.0));
        }
    }
    let build = || -> Result<Models, Stop> {
        let fun = Quad::from_values(&ip, &fun_val)?;
        let cub: Result<Vec<Quad>, Stop> = (0..m_ub).map(|i| Quad::from_values(&ip, &cub_val.iter().map(|r| r[i]).collect::<Vec<_>>())).collect();
        let ceq: Result<Vec<Quad>, Stop> = (0..m_eq).map(|i| Quad::from_values(&ip, &ceq_val.iter().map(|r| r[i]).collect::<Vec<_>>())).collect();
        Ok(Models { ip: Interp { n, x_base: ip.x_base.clone(), xpt: ip.xpt.clone(), cache: RefCell::new(None) }, fun_val: fun_val.clone(), cub_val: cub_val.clone(), ceq_val: ceq_val.clone(), fun, cub: cub?, ceq: ceq? })
    };
    let models = match build() {
        Ok(m) => m,
        Err(_) => return Ok(finish(&mut pb, false, CobyqaStatus::LinearAlgebra, 0, 0.0)),
    };
    let nonlinear = m_ub + m_eq > 0;
    let constrained = nonlinear || !lin.a_ub.is_empty() || !lin.a_eq.is_empty();
    let (l_ub, l_eq) = (lin.a_ub.len(), lin.a_eq.len());
    let mut tr = Tr { n, xl: xl.clone(), xu: xu.clone(), constrained, nonlinear, c, lin: lin.clone(), models, penalty: 0.0, best_index: 0, lm_ub: vec![0.0; m_ub], lm_eq: vec![0.0; m_eq], lm_lin_ub: vec![0.0; l_ub], lm_lin_eq: vec![0.0; l_eq], resolution: rhobeg, radius: rhobeg };
    tr.set_best_index();
    let xb = tr.x_best();
    tr.set_multipliers(&xb);

    let eval_step = |pb: &mut Pb<Reduced<P>>, tr: &Tr, step: &[f64]| -> Result<(f64, V, V), Stop> {
        if pb.n_eval >= max_eval {
            return Err(Stop::MaxEval);
        }
        let x_eval = add(&tr.x_best(), step);
        let (f, cub, ceq) = pb.eval(&x_eval, tr.penalty)?;
        if f <= options.target && maxcv_of(&tr.lin, &x_eval, &cub, &ceq) <= options.feasibility_tol {
            return Err(Stop::Target);
        }
        Ok((f, cub, ceq))
    };
    let stop_status = |s: &Stop| match s {
        Stop::Target => (true, CobyqaStatus::TargetReached),
        Stop::Callback => (true, CobyqaStatus::CallbackStop),
        Stop::MaxEval => (false, CobyqaStatus::MaxEvaluations),
        Stop::LinAlg => (false, CobyqaStatus::LinearAlgebra),
    };

    let mut n_iter = 0;
    let mut n_short = 0;
    let mut n_very_short = 0;
    let mut n_alt = 0;
    let (success, status);
    'main: loop {
        if n_iter >= max_iter {
            status = CobyqaStatus::MaxIterations;
            success = false;
            break;
        }
        n_iter += 1;
        if norm(&sub(&tr.x_best(), &tr.models.ip.x_base)) >= tr.c.large_shift_factor * tr.radius {
            let xb = tr.x_best();
            tr.models.shift_x_base(&xb);
        }
        let radius_save = tr.radius;
        let (ns, ts) = tr.trust_region_step();
        let mut step = add(&ns, &ts);
        let s_norm = norm(&step);
        let mut k_new = 0usize;
        let (enhance, improve);
        if s_norm <= tr.c.short_step_threshold * tr.resolution {
            let r = tr.radius * tr.c.decrease_resolution_factor;
            tr.set_radius(r);
            if radius_save > tr.resolution {
                n_short = 0;
                n_very_short = 0;
            } else {
                n_short += 1;
                n_very_short += 1;
                if s_norm > 0.1 * tr.resolution {
                    n_very_short = 0;
                }
            }
            enhance = n_short >= 5 || n_very_short >= 3;
            if enhance {
                n_short = 0;
                n_very_short = 0;
                improve = false;
            } else {
                match tr.index_to_remove(None) {
                    Ok((k, dist)) => {
                        k_new = k;
                        improve = dist > tr.radius.max(tr.c.resolution_factor * tr.resolution);
                    }
                    Err(s) => {
                        (success, status) = stop_status(&s);
                        break 'main;
                    }
                }
            }
        } else {
            let same_best = tr.increase_penalty(&step);
            if same_best {
                let (mut f, mut cub, mut ceq) = match eval_step(&mut pb, &tr, &step) {
                    Ok(v) => v,
                    Err(s) => {
                        (success, status) = stop_status(&s);
                        break 'main;
                    }
                };
                let merit_old = tr.merit_vals(&tr.x_best(), tr.fun_best(), tr.cub_best(), tr.ceq_best());
                let merit_new = tr.merit_vals(&add(&tr.x_best(), &step), f, &cub, &ceq);
                if tr.nonlinear && merit_new > merit_old && norm(&ns) > tr.c.byrd_omojokun_factor * tr.c.byrd_omojokun_factor * tr.radius {
                    let soc = tr.second_order_correction(&step);
                    if norm(&soc) > 0.0 {
                        axpy(&mut step, 1.0, &soc);
                        match eval_step(&mut pb, &tr, &step) {
                            Ok(v) => (f, cub, ceq) = v,
                            Err(s) => {
                                (success, status) = stop_status(&s);
                                break 'main;
                            }
                        }
                    }
                }
                let ratio = tr.reduction_ratio(&step, f, &cub, &ceq);
                let x_new = add(&tr.x_best(), &step);
                let k = match tr.index_to_remove(Some(&x_new)) {
                    Ok((k, _)) => k,
                    Err(s) => {
                        (success, status) = stop_status(&s);
                        break 'main;
                    }
                };
                let ill = match tr.models.update_interpolation(k, &x_new, f, &cub, &ceq) {
                    Ok(v) => v,
                    Err(s) => {
                        (success, status) = stop_status(&s);
                        break 'main;
                    }
                };
                tr.set_best_index();
                tr.update_radius(&step, ratio);
                if tr.radius <= tr.resolution {
                    if ratio >= tr.c.very_low_ratio {
                        n_alt = 0;
                    } else {
                        n_alt += 1;
                        let xb = tr.x_best();
                        let grad = tr.models.fun.grad(&xb, &tr.models.ip);
                        let alt = match Quad::from_values(&tr.models.ip, &tr.models.fun_val) {
                            Ok(q) => q.grad(&xb, &tr.models.ip),
                            Err(s) => {
                                (success, status) = stop_status(&s);
                                break 'main;
                            }
                        };
                        if norm(&grad) < tr.c.large_gradient_factor * norm(&alt) {
                            n_alt = 0;
                        }
                        if n_alt >= 3 {
                            if let Err(s) = tr.models.reset() {
                                (success, status) = stop_status(&s);
                                break 'main;
                            }
                            n_alt = 0;
                        }
                    }
                }
                tr.set_multipliers(&x_new);
                match tr.index_to_remove(None) {
                    Ok((k2, dist)) => {
                        k_new = k2;
                        improve = ill || (ratio <= tr.c.low_ratio && dist > tr.radius.max(tr.c.resolution_factor * tr.resolution));
                    }
                    Err(s) => {
                        (success, status) = stop_status(&s);
                        break 'main;
                    }
                }
                enhance = radius_save <= tr.resolution && ratio <= tr.c.low_ratio && !improve;
            } else {
                enhance = false;
                improve = false;
            }
        }
        if enhance {
            if tr.resolution <= rhoend {
                success = true;
                status = CobyqaStatus::RadiusReached;
                break;
            }
            tr.enhance_resolution(rhoend);
            tr.decrease_penalty();
        }
        if improve {
            let step = match tr.geometry_step(k_new) {
                Ok(s) => s,
                Err(s) => {
                    (success, status) = stop_status(&s);
                    break 'main;
                }
            };
            let (f, cub, ceq) = match eval_step(&mut pb, &tr, &step) {
                Ok(v) => v,
                Err(s) => {
                    (success, status) = stop_status(&s);
                    break 'main;
                }
            };
            let x_new = add(&tr.x_best(), &step);
            if let Err(s) = tr.models.update_interpolation(k_new, &x_new, f, &cub, &ceq) {
                (success, status) = stop_status(&s);
                break 'main;
            }
            tr.set_best_index();
        }
    }
    Ok(finish(&mut pb, success, status, n_iter, tr.penalty))
}
// ANCHOR_END: cobyqa

#[cfg(test)]
mod tests {
    use super::*;

    struct Rosen;
    impl ConstrainedProblem for Rosen {
        fn objective(&self, x: &[f64]) -> f64 {
            100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2)
        }
    }

    struct Disc;
    impl ConstrainedProblem for Disc {
        fn objective(&self, x: &[f64]) -> f64 {
            Rosen.objective(x)
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x[0] * x[0] + x[1] * x[1] - 1.5]
        }
    }

    struct Tutorial;
    impl ConstrainedProblem for Tutorial {
        fn objective(&self, x: &[f64]) -> f64 {
            x[0] * x[1]
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x[0] * x[0] + x[1] * x[1] - 1.0, -x[1]]
        }
    }

    struct Hs071;
    impl ConstrainedProblem for Hs071 {
        fn objective(&self, x: &[f64]) -> f64 {
            x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
        }
        fn inequalities(&self, x: &[f64]) -> Vec<f64> {
            vec![25.0 - x[0] * x[1] * x[2] * x[3]]
        }
        fn equalities(&self, x: &[f64]) -> Vec<f64> {
            vec![x.iter().map(|v| v * v).sum::<f64>() - 40.0]
        }
    }

    struct Weighted;
    impl ConstrainedProblem for Weighted {
        fn objective(&self, x: &[f64]) -> f64 {
            x.iter().enumerate().map(|(i, v)| (i as f64 + 1.0) * (v - 1.0).powi(2)).sum()
        }
    }

    // The evaluation counts below are SciPy's (1.17, `minimize(method='COBYQA')`) with a margin: 144, 103,
    // 31, 49 (which stops short of feasibility there) and 29.
    #[test]
    fn matches_scipy_on_unconstrained_and_nonlinearly_constrained_problems() {
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], None, None, CobyqaOptions::default()).unwrap();
        assert!(r.success && (r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4 && r.nfev < 220, "{:?} {}", r.x, r.nfev);
        let r = cobyqa(&Disc, vec![-1.0, 0.0], None, None, CobyqaOptions::default()).unwrap();
        assert!(r.success && (r.x[0] - 0.907234).abs() < 1e-5 && (r.x[1] - 0.822755).abs() < 1e-5 && r.nfev < 160, "{:?} {}", r.x, r.nfev);
        assert!((r.fun - 0.00861565).abs() < 1e-7);
        let r = cobyqa(&Tutorial, vec![1.0, 1.0], None, None, CobyqaOptions::default()).unwrap();
        let s = 0.5f64.sqrt();
        assert!(r.success && (r.x[0] + s).abs() < 1e-5 && (r.x[1] - s).abs() < 1e-5 && r.nfev < 60, "{:?} {}", r.x, r.nfev);
        // Bounds and one inequality and one equality constraint: Hock and Schittkowski's no. 71.
        let r = cobyqa(&Hs071, vec![1.0, 5.0, 5.0, 1.0], Some(&[1.0; 4]), Some(&[5.0; 4]), CobyqaOptions::default()).unwrap();
        let want = [1.0, 4.743, 3.82115, 1.379408];
        assert!(r.success && r.maxcv < 1e-6 && (r.fun - 17.014017).abs() < 1e-4 && r.x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3) && r.nfev < 100, "{r:?}");
    }

    #[test]
    fn bounds_fixed_variables_and_errors() {
        let r = cobyqa(&Weighted, vec![0.0; 5], Some(&[-2.0; 5]), Some(&[0.5; 5]), CobyqaOptions::default()).unwrap();
        assert!(r.success && r.x.iter().all(|v| (v - 0.5).abs() < 1e-6) && (r.fun - 3.75).abs() < 1e-8 && r.nfev < 50, "{r:?}");
        // The second variable is fixed at 0.25 by its bounds.
        let r = cobyqa(&Weighted, vec![0.0, 0.25, 0.0], Some(&[-3.0, 0.25, -3.0]), Some(&[3.0, 0.25, 3.0]), CobyqaOptions::default()).unwrap();
        assert!(r.success && (r.x[0] - 1.0).abs() < 1e-4 && r.x[1] == 0.25 && (r.x[2] - 1.0).abs() < 1e-4, "{:?}", r.x);
        let r = cobyqa(&Weighted, vec![0.0, 0.0], Some(&[1.0, 1.0]), Some(&[1.0, 1.0]), CobyqaOptions::default()).unwrap();
        assert_eq!(r.status, CobyqaStatus::AllFixed);
        let r = cobyqa(&Weighted, vec![0.0, 0.0], Some(&[1.0, 0.0]), Some(&[0.0, 1.0]), CobyqaOptions::default()).unwrap();
        assert_eq!(r.status, CobyqaStatus::InfeasibleBounds);
        assert!(cobyqa(&Weighted, vec![], None, None, CobyqaOptions::default()).is_err());
        assert!(cobyqa(&Weighted, vec![0.0], None, None, CobyqaOptions::with_radii(1e-3, 1.0)).is_err());
        // An evaluation budget that runs out, and a target that is reached.
        let o = CobyqaOptions { max_evaluations: Some(12), ..Default::default() };
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], None, None, o).unwrap();
        assert_eq!(r.status, CobyqaStatus::MaxEvaluations);
        let o = CobyqaOptions { target: 1.0, ..Default::default() };
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], None, None, o).unwrap();
        assert!(r.status == CobyqaStatus::TargetReached && r.fun <= 1.0);
    }

    #[test]
    fn a_pure_equality_constrained_problem_and_a_full_quadratic_model() {
        struct Line;
        impl ConstrainedProblem for Line {
            fn objective(&self, x: &[f64]) -> f64 {
                x[0] * x[0] + x[1] * x[1]
            }
            fn equalities(&self, x: &[f64]) -> Vec<f64> {
                vec![x[0] + x[1] - 1.0]
            }
        }
        let r = cobyqa(&Line, vec![2.0, -1.0], None, None, CobyqaOptions::default()).unwrap();
        assert!(r.success && (r.x[0] - 0.5).abs() < 1e-5 && (r.x[1] - 0.5).abs() < 1e-5, "{:?}", r.x);
        // The full model (n + 1)(n + 2)/2 interpolates a quadratic function exactly: very few iterations.
        let o = CobyqaOptions { npt: Some(6), ..Default::default() };
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], None, None, o).unwrap();
        assert!(r.success && (r.x[0] - 1.0).abs() < 1e-4, "{:?} {}", r.x, r.nfev);
        let o = CobyqaOptions { npt: Some(7), ..Default::default() };
        assert!(cobyqa(&Rosen, vec![-1.2, 1.0], None, None, o).is_err());
    }

    // SciPy 1.17's COBYQA on the same problems: (1.4, 1.7) after 30 evaluations; (0.618796, 0.381204)
    // after 88; (−1.612771, 2.612771) after 33; and a callback that stops it at its 20th evaluation.
    #[test]
    fn linear_constraints_scaling_callback_and_history() {
        struct Wiki;
        impl ConstrainedProblem for Wiki {
            fn objective(&self, x: &[f64]) -> f64 {
                (x[0] - 1.0).powi(2) + (x[1] - 2.5).powi(2)
            }
        }
        let l = LinearConstraints { a_ub: vec![vec![-1.0, 2.0], vec![1.0, 2.0], vec![1.0, -2.0]], b_ub: vec![2.0, 6.0, 2.0], ..Default::default() };
        let r = cobyqa_with(&Wiki, vec![2.0, 0.0], Some(&[0.0, 0.0]), None, Some(&l), CobyqaOptions::default(), None).unwrap();
        assert!(r.success && (r.x[0] - 1.4).abs() < 1e-5 && (r.x[1] - 1.7).abs() < 1e-5 && (r.fun - 0.8).abs() < 1e-8 && r.nfev < 40, "{r:?}");
        let l = LinearConstraints { a_ub: vec![vec![1.0, 1.0]], b_ub: vec![1.0], ..Default::default() };
        let r = cobyqa_with(&Rosen, vec![-1.2, 1.0], None, None, Some(&l), CobyqaOptions::default(), None).unwrap();
        assert!(r.success && (r.x[0] - 0.618796).abs() < 1e-4 && (r.x[1] - 0.381204).abs() < 1e-4 && (r.fun - 0.14560702).abs() < 1e-6 && r.nfev < 130, "{r:?}");
        let l = LinearConstraints { a_eq: vec![vec![1.0, 1.0]], b_eq: vec![1.0], ..Default::default() };
        let r = cobyqa_with(&Rosen, vec![-1.2, 1.0], None, None, Some(&l), CobyqaOptions::default(), None).unwrap();
        assert!(r.success && (r.x[0] + 1.612771).abs() < 1e-4 && (r.x[1] - 2.612771).abs() < 1e-4 && r.maxcv < 1e-10, "{r:?}");
        // Linear constraints with a fixed variable: x₁ = 0.5 is substituted.
        let l = LinearConstraints { a_ub: vec![vec![1.0, 1.0, 1.0]], b_ub: vec![1.0], ..Default::default() };
        let r = cobyqa_with(&Weighted, vec![0.0, 0.5, 0.0], Some(&[-3.0, 0.5, -3.0]), Some(&[3.0, 0.5, 3.0]), Some(&l), CobyqaOptions::default(), None).unwrap();
        assert!(r.success && r.x[1] == 0.5 && r.x[0] + r.x[2] <= 0.5 + 1e-6 && r.maxcv < 1e-8, "{r:?}");
        assert!(cobyqa_with(&Wiki, vec![2.0, 0.0], None, None, Some(&LinearConstraints { a_ub: vec![vec![1.0]], b_ub: vec![1.0], ..Default::default() }), CobyqaOptions::default(), None).is_err());

        // Scaling to the unit box changes the path, not the answer (it is in the original variables).
        let o = CobyqaOptions::default().with_scale(true);
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], Some(&[-2.0, -2.0]), Some(&[2.0, 2.0]), o).unwrap();
        assert!(r.success && (r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4 && r.nfev < 180, "{r:?}");
        let r = cobyqa(&Weighted, vec![0.0; 5], Some(&[-2.0; 5]), Some(&[0.5; 5]), o).unwrap();
        assert!(r.success && r.x.iter().all(|v| (v - 0.5).abs() < 1e-6) && r.nfev < 50, "{r:?}");

        // The callback sees the best point after each evaluation; stopping at the 20th is SciPy's run.
        let mut calls = 0;
        let mut cb = |_x: &[f64]| {
            calls += 1;
            calls >= 20
        };
        let r = cobyqa_with(&Rosen, vec![-1.2, 1.0], None, None, None, CobyqaOptions::default(), Some(&mut cb)).unwrap();
        assert!(r.status == CobyqaStatus::CallbackStop && r.success && r.nfev == 20 && (r.fun - 2.89673748).abs() < 1e-6, "{r:?}");

        // History and filter size.
        let r = cobyqa(&Rosen, vec![-1.2, 1.0], None, None, CobyqaOptions::default().with_history(5).with_filter_size(1)).unwrap();
        assert_eq!(r.fun_history.len(), 5);
        assert_eq!(r.maxcv_history.len(), 5);
        assert!(r.fun_history.iter().all(|&v| v < 1e-6) && r.success, "{r:?}");
        assert!(cobyqa(&Rosen, vec![-1.2, 1.0], None, None, CobyqaOptions::default()).unwrap().fun_history.is_empty());
    }

    #[test]
    fn constants_are_validated_and_can_be_changed() {
        let bad = CobyqaConstants { decrease_radius_factor: 1.5, ..Default::default() };
        assert!(cobyqa(&Rosen, vec![-1.2, 1.0], None, None, CobyqaOptions::default().with_constants(bad)).is_err());
        let bad = CobyqaConstants { decrease_radius_threshold: 2.0, ..Default::default() }; // not below the increase factor
        assert!(bad.validate().is_err());
        assert!(CobyqaConstants::default().validate().is_ok());
        let c = CobyqaConstants { improve_tcg: false, byrd_omojokun_factor: 0.7, ..Default::default() };
        let r = cobyqa(&Disc, vec![-1.0, 0.0], None, None, CobyqaOptions::default().with_constants(c)).unwrap();
        assert!(r.success && (r.x[0] - 0.907234).abs() < 1e-4 && (r.x[1] - 0.822755).abs() < 1e-4, "{r:?}");
    }
}
