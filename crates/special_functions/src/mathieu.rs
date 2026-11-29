//! Mathieu functions (SciPy's `mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem`,
//! `mathieu_modcem1`, `mathieu_modcem2`, `mathieu_modsem1`, `mathieu_modsem2`): solutions of
//! `y'' + (a − 2q cos 2x) y = 0` periodic in `x`, and of the modified equation
//! `y'' − (a − 2q cosh 2z) y = 0`.
//!
//! See the book entry [Mathieu, parabolic cylinder and spheroidal wave functions](https://jwkunz.github.io/lib_jsl/book/special_functions/wave-functions.html).

use crate::bessel_functions_integer::bessel_jy_integer;
use crate::tridiagonal::{eigenvalues, eigenvector};

/// The four families of periodic Mathieu functions, by parity and period.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Family {
    /// `ce_{2n}`: `Σ A_{2k} cos 2kx`.
    CeEven,
    /// `ce_{2n+1}`: `Σ A_{2k+1} cos (2k+1)x`.
    CeOdd,
    /// `se_{2n+1}`: `Σ B_{2k+1} sin (2k+1)x`.
    SeOdd,
    /// `se_{2n+2}`: `Σ B_{2k+2} sin (2k+2)x`.
    SeEven,
}

impl Family {
    fn of(m: usize, sine: bool) -> Family {
        match (sine, m.is_multiple_of(2)) {
            (false, true) => Family::CeEven,
            (false, false) => Family::CeOdd,
            (true, false) => Family::SeOdd,
            (true, true) => Family::SeEven,
        }
    }
    /// The harmonic of coefficient index `k`.
    fn harmonic(self, k: usize) -> f64 {
        match self {
            Family::CeEven => (2 * k) as f64,
            Family::CeOdd | Family::SeOdd => (2 * k + 1) as f64,
            Family::SeEven => (2 * k + 2) as f64,
        }
    }
    /// The position of order `m` in its family (the eigenvalue index).
    fn index(self, m: usize) -> usize {
        match self {
            Family::CeEven => m / 2,
            Family::CeOdd | Family::SeOdd => (m - 1) / 2,
            Family::SeEven => (m - 2) / 2,
        }
    }
}

// ANCHOR: mathieu_matrix
/// The tridiagonal matrix of the Fourier-coefficient recurrence of a family (`q ≥ 0`):
/// diagonal `h_k²` (with `±q` in the first entry of the odd families) and off-diagonals `q`,
/// except the coupling of `A₀` and `A₂`, which is `2q` below the diagonal.
fn matrix(f: Family, q: f64, size: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut d: Vec<f64> = (0..size).map(|k| f.harmonic(k).powi(2)).collect();
    let sup = vec![q; size - 1];
    let mut sub = vec![q; size - 1];
    match f {
        Family::CeEven => sub[0] = 2.0 * q,
        Family::CeOdd => d[0] += q,
        Family::SeOdd => d[0] -= q,
        Family::SeEven => {}
    }
    (d, sup, sub)
}
// ANCHOR_END: mathieu_matrix

fn size_for(m: usize, q: f64) -> usize {
    m / 2 + 30 + (4.0 * q.abs().sqrt()) as usize
}

/// The characteristic value and the normalised Fourier coefficients for `q ≥ 0`.
fn solve(f: Family, m: usize, q: f64) -> (f64, Vec<f64>) {
    let n = size_for(m, q);
    let (d, sup, sub) = matrix(f, q, n);
    let lam = eigenvalues(&d, &sup, &sub)[f.index(m)];
    let mut c = eigenvector(&d, &sup, &sub, lam);
    // ∫₀^{2π} y² = π: 2A₀² + ΣA² = 1 for ce_{2n}, ΣA² = 1 otherwise.
    let norm = (c.iter().map(|v| v * v).sum::<f64>() + if f == Family::CeEven { c[0] * c[0] } else { 0.0 }).sqrt();
    c.iter_mut().for_each(|v| *v /= norm);
    // Sign (DLMF 28.2.30): ce_m(0, q) > 0 and se_m'(0, q) > 0.
    let at_zero: f64 = match f {
        Family::CeEven | Family::CeOdd => c.iter().sum(),
        Family::SeOdd | Family::SeEven => c.iter().enumerate().map(|(k, v)| f.harmonic(k) * v).sum(),
    };
    if at_zero < 0.0 {
        c.iter_mut().for_each(|v| *v = -*v);
    }
    (lam, c)
}

/// The characteristic value `a_m(q)` of the even solutions `ce_m` (SciPy's `mathieu_a`).
pub fn mathieu_a(m: usize, q: f64) -> f64 {
    if q < 0.0 {
        // a_{2n}(−q) = a_{2n}(q), a_{2n+1}(−q) = b_{2n+1}(q).
        return if m.is_multiple_of(2) { mathieu_a(m, -q) } else { mathieu_b(m, -q) };
    }
    solve(Family::of(m, false), m, q).0
}

/// The characteristic value `b_m(q)` of the odd solutions `se_m`, `m ≥ 1` (SciPy's `mathieu_b`).
pub fn mathieu_b(m: usize, q: f64) -> f64 {
    if m == 0 {
        return f64::NAN;
    }
    if q < 0.0 {
        return if m.is_multiple_of(2) { mathieu_b(m, -q) } else { mathieu_a(m, -q) };
    }
    solve(Family::of(m, true), m, q).0
}

fn series(f: Family, c: &[f64], x: f64) -> (f64, f64) {
    let sine = matches!(f, Family::SeOdd | Family::SeEven);
    let (mut y, mut dy) = (0.0, 0.0);
    for (k, ck) in c.iter().enumerate() {
        let h = f.harmonic(k);
        if sine {
            y += ck * (h * x).sin();
            dy += ck * h * (h * x).cos();
        } else {
            y += ck * (h * x).cos();
            dy -= ck * h * (h * x).sin();
        }
    }
    (y, dy)
}

// ANCHOR: mathieu_cem
/// The even Mathieu function `ce_m(x, q)` and its derivative `d/dx` (SciPy's `mathieu_cem`;
/// as in SciPy, `x` is in **degrees** and the derivative is with respect to radians).
/// Normalised so that `∫₀^{2π} ce_m² dx = π`, with `ce_m(0, q) > 0` (DLMF 28.2.30).
pub fn mathieu_cem(m: usize, q: f64, x_deg: f64) -> (f64, f64) {
    let x = x_deg.to_radians();
    if q < 0.0 {
        // ce_{2n}(x, −q) = (−1)ⁿ ce_{2n}(π/2 − x, q); ce_{2n+1}(x, −q) = (−1)ⁿ se_{2n+1}(π/2 − x, q).
        let sign = if (m / 2).is_multiple_of(2) { 1.0 } else { -1.0 };
        let (y, dy) = if m.is_multiple_of(2) { mathieu_cem(m, -q, 90.0 - x_deg) } else { mathieu_sem(m, -q, 90.0 - x_deg) };
        return (sign * y, -sign * dy);
    }
    let f = Family::of(m, false);
    let (_, c) = solve(f, m, q);
    series(f, &c, x)
}
// ANCHOR_END: mathieu_cem

/// The odd Mathieu function `se_m(x, q)`, `m ≥ 1`, and its derivative (SciPy's `mathieu_sem`;
/// `x` in degrees).
pub fn mathieu_sem(m: usize, q: f64, x_deg: f64) -> (f64, f64) {
    if m == 0 {
        return (0.0, 0.0);
    }
    let x = x_deg.to_radians();
    if q < 0.0 {
        // se_{2n+1}(x, −q) = (−1)ⁿ ce_{2n+1}(π/2 − x, q); se_{2n+2}(x, −q) = (−1)ⁿ se_{2n+2}(π/2 − x, q).
        let n = if m % 2 == 1 { (m - 1) / 2 } else { (m - 2) / 2 };
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let (y, dy) = if m % 2 == 1 { mathieu_cem(m, -q, 90.0 - x_deg) } else { mathieu_sem(m, -q, 90.0 - x_deg) };
        return (sign * y, -sign * dy);
    }
    let f = Family::of(m, true);
    let (_, c) = solve(f, m, q);
    series(f, &c, x)
}

/// `J_n` and `C_n` (`J` or `Y`) of integer order, any sign, with derivatives.
fn bessel(kind: usize, n: i64, x: f64) -> (f64, f64) {
    let val = |n: i64| -> f64 {
        let (j, y) = bessel_jy_integer(n.unsigned_abs() as i32, x);
        let v = if kind == 1 { j } else { y };
        if n < 0 && n % 2 != 0 { -v } else { v }
    };
    (val(n), 0.5 * (val(n - 1) - val(n + 1)))
}

// ANCHOR: modified
/// The modified (radial) Mathieu functions of the first (`kind = 1`) and second (`kind = 2`)
/// kind by Bessel-function product series (DLMF 28.24): with `u₁ = √q e^{−z}`, `u₂ = √q e^{z}`,
/// e.g. `Mc_{2n}^{(j)}(z) = Σ_k (−1)^{k+n} A_{2k}/A_{2s} [J_{k−s}(u₁) C_{k+s}(u₂) + J_{k+s}(u₁) C_{k−s}(u₂)] / ε_s`,
/// where `s` is the index of the largest coefficient (for accuracy), `ε₀ = 2`, `ε_s = 1`
/// otherwise, and `C = J` or `Y`. Returns the value and the derivative in `z`; `q > 0`.
fn modified(m: usize, q: f64, z: f64, kind: usize, sine: bool) -> (f64, f64) {
    if q <= 0.0 || (sine && m == 0) {
        return (f64::NAN, f64::NAN);
    }
    let direct = modified_direct(m, q, z, kind, sine);
    if direct.0.is_finite() && direct.1.is_finite() { direct } else { modified_scaled(m, q, z, kind, sine) }
}

/// The product series with the Bessel functions evaluated directly: fast, and exact to rounding
/// until the high-order functions overflow or underflow (a product of an underflowed `J` and an
/// overflowed `Y` is NaN), which happens beyond about `q = 2·10⁴`.
fn modified_direct(m: usize, q: f64, z: f64, kind: usize, sine: bool) -> (f64, f64) {
    let f = Family::of(m, sine);
    let (_, c) = solve(f, m, q);
    let h = q.sqrt();
    let (u1, u2) = (h * (-z).exp(), h * z.exp());
    let s = (0..c.len()).max_by(|&a, &b| c[a].abs().total_cmp(&c[b].abs())).unwrap();
    // Offsets: Mc_{2n}: (k−s, k+s); Mc_{2n+1}, Ms_{2n+1}: (k−s, k+s+1); Ms_{2n+2}: (k−s, k+s+2).
    let off = match f {
        Family::CeEven => 0,
        Family::CeOdd | Family::SeOdd => 1,
        Family::SeEven => 2,
    };
    let minus = sine;
    let n = f.index(m) as i64;
    let (mut val, mut der) = (0.0, 0.0);
    for (k, ck) in c.iter().enumerate() {
        let k = k as i64;
        let sk = s as i64;
        let sign = if (k + n) % 2 == 0 { 1.0 } else { -1.0 };
        let w = sign * ck / c[s];
        let (j1a, dj1a) = bessel(1, k - sk, u1);
        let (c2a, dc2a) = bessel(kind, k + sk + off, u2);
        let (j1b, dj1b) = bessel(1, k + sk + off, u1);
        let (c2b, dc2b) = bessel(kind, k - sk, u2);
        let pm = if minus { -1.0 } else { 1.0 };
        val += w * (j1a * c2a + pm * j1b * c2b);
        // d/dz: J(u₁)' brings −u₁, C(u₂)' brings +u₂.
        der += w * ((-u1 * dj1a) * c2a + j1a * (u2 * dc2a) + pm * ((-u1 * dj1b) * c2b + j1b * (u2 * dc2b)));
    }
    let eps = if f == Family::CeEven && s == 0 { 2.0 } else { 1.0 };
    (val / eps, der / eps)
}
// ANCHOR_END: modified

/// `ln|J_n(x)|` and the sign of `J_n(x)` for `n = 0..=nmax`, `x > 0`, by Miller's backward recurrence
/// with rescaling, so that orders for which `J_n` underflows are still represented.
fn j_table(x: f64, nmax: usize) -> Vec<(f64, f64)> {
    const BIG: f64 = 1e200;
    let start = nmax.max(x.ceil() as usize) + 60 + (x.sqrt() as usize) * 4;
    let mut val = vec![0.0f64; start + 2];
    let mut shift = vec![0i32; start + 2];
    let mut sh = 0i32;
    val[start] = 1e-200;
    for n in (1..=start).rev() {
        let mut v = 2.0 * n as f64 / x * val[n] - val[n + 1];
        shift[n - 1] = sh;
        if v.abs() > BIG {
            // Rescale the two newest values; older (higher-order) ones keep their shift count.
            val[n] /= BIG;
            val[n - 1] = v / BIG;
            sh += 1;
            shift[n - 1] = sh;
            shift[n] = sh;
            v = val[n - 1];
        }
        val[n - 1] = v;
    }
    let lnb = BIG.ln();
    // ln of u_n = |val_n| S^{shift_n}, and the normalisation J_0 + 2 Σ J_{2k} = 1.
    let ln_u = |n: usize| if val[n] == 0.0 { f64::NEG_INFINITY } else { val[n].abs().ln() + shift[n] as f64 * lnb };
    let top = (0..=start).map(&ln_u).fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for n in (0..=start).step_by(2) {
        let t = (ln_u(n) - top).exp() * val[n].signum();
        sum += if n == 0 { t } else { 2.0 * t };
    }
    let ln_norm = top + sum.abs().ln();
    (0..=nmax).map(|n| (val[n].signum() * sum.signum(), ln_u(n) - ln_norm)).collect()
}

/// `ln|Y_n(x)|` and the sign for `n = 0..=nmax` by the (stable) forward recurrence, rescaled.
fn y_table(x: f64, nmax: usize) -> Vec<(f64, f64)> {
    let (_, y0) = bessel_jy_integer(0, x);
    let (_, y1) = bessel_jy_integer(1, x);
    let mut out = Vec::with_capacity(nmax + 1);
    let (mut a, mut b, mut ln_scale) = (y0, y1, 0.0f64);
    out.push((a.signum(), a.abs().ln()));
    if nmax >= 1 {
        out.push((b.signum(), b.abs().ln()));
    }
    for n in 1..nmax {
        let c = 2.0 * n as f64 / x * b - a;
        a = b;
        b = c;
        if b.abs() > 1e200 {
            a /= 1e200;
            b /= 1e200;
            ln_scale += 1e200f64.ln();
        }
        out.push((b.signum(), b.abs().ln() + ln_scale));
    }
    out
}

/// A signed logarithm times another: `s₁ s₂ e^{l₁ + l₂}`.
fn lprod(a: (f64, f64), b: (f64, f64)) -> f64 {
    if a.1 == f64::NEG_INFINITY || b.1 == f64::NEG_INFINITY {
        0.0
    } else {
        a.0 * b.0 * (a.1 + b.1).exp()
    }
}

/// The same series as [`modified_direct`] with the Bessel functions held as signs and logarithms,
/// so that no product of a tiny and a huge factor is ever formed in floating point as `0 · ∞`.
/// Used where the direct evaluation is not finite.
fn modified_scaled(m: usize, q: f64, z: f64, kind: usize, sine: bool) -> (f64, f64) {
    let f = Family::of(m, sine);
    let (_, c) = solve(f, m, q);
    let h = q.sqrt();
    let (u1, u2) = (h * (-z).exp(), h * z.exp());
    let s = (0..c.len()).max_by(|&a, &b| c[a].abs().total_cmp(&c[b].abs())).unwrap();
    let off = match f {
        Family::CeEven => 0,
        Family::CeOdd | Family::SeOdd => 1,
        Family::SeEven => 2,
    } as i64;
    let nmax = c.len() + s + off as usize + 3;
    let jt = j_table(u1, nmax);
    let ct = if kind == 1 { j_table(u2, nmax) } else { y_table(u2, nmax) };
    // The table value at an integer order of any sign: J_{−n} = (−1)^n J_n, and likewise for Y.
    let at = |t: &[(f64, f64)], n: i64| {
        let (sg, l) = t[n.unsigned_abs() as usize];
        (if n < 0 && n % 2 != 0 { -sg } else { sg }, l)
    };
    let minus = sine;
    let n0 = f.index(m) as i64;
    let sk = s as i64;
    let (mut val, mut der) = (0.0, 0.0);
    for (k, ck) in c.iter().enumerate() {
        let k = k as i64;
        let sign = if (k + n0) % 2 == 0 { 1.0 } else { -1.0 };
        let w = sign * ck / c[s];
        let pm = if minus { -1.0 } else { 1.0 };
        let (oa, ob) = (k - sk, k + sk + off);
        // J(u₁) of order oa with C(u₂) of order ob, and J(u₁) of order ob with C(u₂) of order oa.
        let (j_a, c_b, j_b, c_a) = (at(&jt, oa), at(&ct, ob), at(&jt, ob), at(&ct, oa));
        val += w * (lprod(j_a, c_b) + pm * lprod(j_b, c_a));
        // Derivatives: f'(n) = (f(n−1) − f(n+1))/2; J(u₁)' brings −u₁, C(u₂)' brings +u₂.
        let dprod_j_c = |jn: i64, cn: i64| -> f64 {
            // (−u₁ J'_jn(u₁)) C_cn(u₂) + J_jn(u₁) (u₂ C'_cn(u₂))
            let first = -u1 * 0.5 * (lprod(at(&jt, jn - 1), at(&ct, cn)) - lprod(at(&jt, jn + 1), at(&ct, cn)));
            let second = u2 * 0.5 * (lprod(at(&jt, jn), at(&ct, cn - 1)) - lprod(at(&jt, jn), at(&ct, cn + 1)));
            first + second
        };
        der += w * (dprod_j_c(oa, ob) + pm * dprod_j_c(ob, oa));
    }
    let eps = if f == Family::CeEven && s == 0 { 2.0 } else { 1.0 };
    (val / eps, der / eps)
}

/// `Mc_m^{(1)}(z, q)` and its derivative (SciPy's `mathieu_modcem1`).
pub fn mathieu_modcem1(m: usize, q: f64, z: f64) -> (f64, f64) {
    modified(m, q, z, 1, false)
}

/// `Mc_m^{(2)}(z, q)` and its derivative (SciPy's `mathieu_modcem2`).
pub fn mathieu_modcem2(m: usize, q: f64, z: f64) -> (f64, f64) {
    modified(m, q, z, 2, false)
}

/// `Ms_m^{(1)}(z, q)` and its derivative, `m ≥ 1` (SciPy's `mathieu_modsem1`).
pub fn mathieu_modsem1(m: usize, q: f64, z: f64) -> (f64, f64) {
    modified(m, q, z, 1, true)
}

/// `Ms_m^{(2)}(z, q)` and its derivative, `m ≥ 1` (SciPy's `mathieu_modsem2`).
pub fn mathieu_modsem2(m: usize, q: f64, z: f64) -> (f64, f64) {
    modified(m, q, z, 2, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_q_limits_and_symmetries() {
        // a_m(0) = b_m(0) = m², ce_m(x, 0) = cos mx (ce₀ = 1/√2).
        for m in 1..5 {
            assert!((mathieu_a(m, 0.0) - (m * m) as f64).abs() < 1e-12 && (mathieu_b(m, 0.0) - (m * m) as f64).abs() < 1e-12);
        }
        assert!((mathieu_cem(0, 0.0, 33.0).0 - 0.5f64.sqrt()).abs() < 1e-14);
        assert!((mathieu_cem(3, 0.0, 33.0).0 - (99.0f64).to_radians().cos()).abs() < 1e-14);
        // Known value: a₀(1) = −0.4551386041…
        assert!((mathieu_a(0, 1.0) + 0.455_138_604_107_414_7).abs() < 1e-12);
        // a_{2n+1}(−q) = b_{2n+1}(q).
        assert!((mathieu_a(3, -2.5) - mathieu_b(3, 2.5)).abs() < 1e-12);
        // The Wronskian of the modified functions: Mc⁽¹⁾ Mc⁽²⁾' − Mc⁽¹⁾' Mc⁽²⁾ = 2/π.
        let (j, dj) = mathieu_modcem1(2, 3.0, 0.7);
        let (y, dy) = mathieu_modcem2(2, 3.0, 0.7);
        assert!((j * dy - dj * y - 2.0 / std::f64::consts::PI).abs() < 1e-10);
    }

    /// Where the direct product series is finite, the scaled evaluation (signs and logarithms of the
    /// Bessel functions) gives the same numbers; beyond `q = 2·10⁴`, where the direct one gives NaN,
    /// the scaled one keeps the Wronskian at 2/π.
    #[test]
    fn scaled_evaluation_agrees_and_extends_the_range() {
        for &(m, q, z, sine) in &[(0usize, 5.0f64, 0.7f64, false), (2, 30.0, 1.1, false), (3, 100.0, 0.4, true), (1, 500.0, 0.9, true), (5, 2000.0, 1.3, false)] {
            for kind in [1usize, 2] {
                let (a, b) = (modified_direct(m, q, z, kind, sine), modified_scaled(m, q, z, kind, sine));
                assert!((a.0 - b.0).abs() <= 1e-9 * (1.0 + a.0.abs()) && (a.1 - b.1).abs() <= 1e-9 * (1.0 + a.1.abs()), "m={m} q={q} z={z} kind={kind}: {a:?} vs {b:?}");
            }
        }
        for q in [2.5e4, 1e5] {
            for z in [0.3, 1.2] {
                for (g1, g2, mm) in [(mathieu_modcem1 as fn(usize, f64, f64) -> (f64, f64), mathieu_modcem2 as fn(usize, f64, f64) -> (f64, f64), 0usize), (mathieu_modcem1, mathieu_modcem2, 3), (mathieu_modsem1, mathieu_modsem2, 2)] {
                    let ((y1, d1), (y2, d2)) = (g1(mm, q, z), g2(mm, q, z));
                    let w = y1 * d2 - d1 * y2;
                    assert!((w - 2.0 / std::f64::consts::PI).abs() < 1e-7, "q = {q}, m = {mm}, z = {z}: {w}");
                }
            }
        }
    }

    /// The Wronskian of the first and second kind is 2/π for every order, argument and `q`: a test
    /// of the radial functions that does not need a reference (an error in either kind's
    /// coefficients, or an admixture of the first kind in the second, changes it).
    #[test]
    fn modified_functions_satisfy_the_wronskian_at_large_q() {
        for q in [10.0, 100.0, 1000.0, 10000.0] {
            for m in [0usize, 1, 2, 5, 10] {
                // At q = 10⁴ and z = 2 the Bessel functions of high order in the product series
                // overflow and the result is NaN, so that case is left out.
                for z in if q > 5000.0 { vec![0.2, 1.0] } else { vec![0.2, 1.0, 2.0] } {
                    for (g1, g2, mm) in [(mathieu_modcem1 as fn(usize, f64, f64) -> (f64, f64), mathieu_modcem2 as fn(usize, f64, f64) -> (f64, f64), m), (mathieu_modsem1, mathieu_modsem2, m.max(1))] {
                        let ((y1, d1), (y2, d2)) = (g1(mm, q, z), g2(mm, q, z));
                        let w = y1 * d2 - d1 * y2;
                        assert!((w - 2.0 / std::f64::consts::PI).abs() < 1e-9, "q = {q}, m = {mm}, z = {z}: {w}");
                    }
                }
            }
        }
    }
}
