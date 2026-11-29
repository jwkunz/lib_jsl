//! Spheroidal wave functions (SciPy's `pro_cv`, `obl_cv`, `pro_ang1`, `obl_ang1`, `pro_rad1`,
//! `obl_rad1`): solutions of `(1 − x²) y'' − 2x y' + (λ − c²x² − m²/(1 − x²)) y = 0` (prolate;
//! `c² → −c²` for oblate), in Flammer's normalisation.
//!
//! See the book entry [Mathieu, parabolic cylinder and spheroidal wave functions](https://jwkunz.github.io/lib_jsl/book/special_functions/wave-functions.html#spheroidal-wave-functions).

use num_complex::Complex;
use crate::bessel_functions_spherical::bessel_spherical;
use crate::spherical_harmonics::associated_legendre;
use crate::tridiagonal::{eigenvalues, eigenvector};

/// `P_l^m(x)` without the Condon-Shortley phase (SciPy's and Flammer's convention).
fn legendre(l: usize, m: usize, x: f64) -> f64 {
    if l < m {
        return 0.0;
    }
    let p = associated_legendre(l as u32, m as i32, x);
    if m % 2 == 1 { -p } else { p }
}

/// `(2m + r)!/r!`.
fn ratio(m: usize, r: usize) -> f64 {
    ((r + 1)..=(r + 2 * m)).map(|k| k as f64).product()
}

// ANCHOR: flammer
/// The characteristic value `λ_mn(c)` and the expansion coefficients `d_r` (`r ≡ n − m`
/// mod 2, step 2) from Flammer's three-term recurrence
/// `α_r d_{r+2} + (β_r − λ) d_r + γ_r d_{r−2} = 0`, with `κ = c²` (prolate) or `−c²` (oblate):
/// `α_r = (2m+r+2)(2m+r+1) κ / ((2m+2r+3)(2m+2r+5))`,
/// `β_r = (m+r)(m+r+1) + (2(m+r)(m+r+1) − 2m² − 1) κ / ((2m+2r−1)(2m+2r+3))`,
/// `γ_r = r(r−1) κ / ((2m+2r−3)(2m+2r−1))`. The coefficients are normalised so that
/// `Σ (2m+r)!/r! d_r = (n+m)!/(n−m)!`: the angular function tends to `P_n^m` as `c → 0`.
fn solve(m: usize, n: usize, c: f64, oblate: bool) -> (f64, Vec<f64>, usize) {
    let kappa = if oblate { -c * c } else { c * c };
    let p = (n - m) % 2;
    let size = (n - m) / 2 + 30 + (1.5 * c.abs()) as usize;
    let r_of = |j: usize| p + 2 * j;
    let (mf, kf) = (m as f64, kappa);
    let d: Vec<f64> = (0..size)
        .map(|j| {
            let r = r_of(j) as f64;
            (mf + r) * (mf + r + 1.0) + (2.0 * (mf + r) * (mf + r + 1.0) - 2.0 * mf * mf - 1.0) * kf / ((2.0 * mf + 2.0 * r - 1.0) * (2.0 * mf + 2.0 * r + 3.0))
        })
        .collect();
    let sup: Vec<f64> = (0..size - 1)
        .map(|j| {
            let r = r_of(j) as f64;
            (2.0 * mf + r + 2.0) * (2.0 * mf + r + 1.0) * kf / ((2.0 * mf + 2.0 * r + 3.0) * (2.0 * mf + 2.0 * r + 5.0))
        })
        .collect();
    let sub: Vec<f64> = (1..size)
        .map(|j| {
            let r = r_of(j) as f64;
            r * (r - 1.0) * kf / ((2.0 * mf + 2.0 * r - 3.0) * (2.0 * mf + 2.0 * r - 1.0))
        })
        .collect();
    let lam = if c == 0.0 { (n * (n + 1)) as f64 } else { eigenvalues(&d, &sup, &sub)[(n - m) / 2] };
    let mut v = if c == 0.0 {
        let mut e = vec![0.0; size];
        e[(n - m) / 2] = 1.0;
        e
    } else {
        eigenvector(&d, &sup, &sub, lam)
    };
    let s: f64 = v.iter().enumerate().map(|(j, dj)| ratio(m, r_of(j)) * dj).sum();
    let target = ratio(m, n - m);
    v.iter_mut().for_each(|x| *x *= target / s);
    (lam, v, p)
}
// ANCHOR_END: flammer

/// The prolate characteristic value `λ_mn(c)` (SciPy's `pro_cv`), `n ≥ m`.
pub fn pro_cv(m: usize, n: usize, c: f64) -> f64 {
    if n < m { f64::NAN } else { solve(m, n, c, false).0 }
}

/// The oblate characteristic value (SciPy's `obl_cv`).
pub fn obl_cv(m: usize, n: usize, c: f64) -> f64 {
    if n < m { f64::NAN } else { solve(m, n, c, true).0 }
}

fn angular(m: usize, n: usize, c: f64, x: f64, oblate: bool) -> (f64, f64) {
    if n < m || x.abs() >= 1.0 {
        return (f64::NAN, f64::NAN);
    }
    let (_, d, p) = solve(m, n, c, oblate);
    let eval = |x: f64| -> (f64, f64) {
        let (mut s, mut ds) = (0.0, 0.0);
        for (j, dj) in d.iter().enumerate() {
            let l = m + p + 2 * j;
            s += dj * legendre(l, m, x);
            // (1 − x²) P_l^m' = (l + m) P_{l−1}^m − l x P_l^m.
            let below = if l >= 1 { legendre(l - 1, m, x) } else { 0.0 };
            ds += dj * ((l + m) as f64 * below - l as f64 * x * legendre(l, m, x)) / (1.0 - x * x);
        }
        (s, ds)
    };
    // Flammer's normalisation: S(c, 0) = P_n^m(0) for even n − m, S'(c, 0) = P_n^m'(0) for odd.
    let (s0, ds0) = eval(0.0);
    let scale = if p == 0 {
        legendre(n, m, 0.0) / s0
    } else {
        let below = if n >= 1 { legendre(n - 1, m, 0.0) } else { 0.0 };
        (n + m) as f64 * below / ds0
    };
    let (s, ds) = eval(x);
    (scale * s, scale * ds)
}

/// The prolate angular function of the first kind `S_mn^{(1)}(c, x)`, `|x| < 1`, and its
/// derivative (SciPy's `pro_ang1`): `Σ' d_r P_{m+r}^m(x)`, scaled as Flammer's so that
/// `S(c, 0) = P_n^m(0)` (`n − m` even) or `S'(c, 0) = P_n^m'(0)` (odd).
pub fn pro_ang1(m: usize, n: usize, c: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, false)
}

/// The oblate angular function of the first kind and its derivative (SciPy's `obl_ang1`).
pub fn obl_ang1(m: usize, n: usize, c: f64, x: f64) -> (f64, f64) {
    angular(m, n, c, x, true)
}

// ANCHOR: radial
/// The radial function of the first kind (Flammer 4.1.17, 5.2.?): with `N = Σ' (2m+r)!/r! d_r`,
/// `R_mn^{(1)}(c, ξ) = (1/N) (1 ∓ 1/ξ²)^{m/2} Σ' i^{r+m−n} (2m+r)!/r! d_r j_{m+r}(cξ)`, the upper
/// sign for prolate (`ξ > 1`), the lower for oblate (`ξ ≥ 0`).
fn radial(m: usize, n: usize, c: f64, xi: f64, oblate: bool) -> (f64, f64) {
    if n < m || (!oblate && xi <= 1.0) || (oblate && xi < 0.0) || c <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (_, d, p) = solve(m, n, c, oblate);
    let norm: f64 = d.iter().enumerate().map(|(j, dj)| ratio(m, p + 2 * j) * dj).sum();
    if oblate && xi == 0.0 {
        // The limit ξ → 0: (1 + 1/ξ²)^{m/2} j_k(cξ) = (1 + ξ²)^{m/2} (cξ)^k ξ^{−m} (1 − …)/(2k+1)!!
        // with k = m + r, so only r = 0 contributes to the value and r = 1 to the derivative.
        let double_factorial = |k: usize| (1..=k).map(|i| (2 * i + 1) as f64).product::<f64>();
        let term = |j: usize| {
            let r = p + 2 * j;
            let half = ((r + m) as i64 - n as i64) / 2;
            let sign = if half.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            sign * ratio(m, r) * d[j] * c.powi((m + r) as i32) /* (cξ)^k ξ^{−m} = c^k ξ^r */ / double_factorial(m + r)
        };
        return if p == 0 { (term(0) / norm, 0.0) } else { (0.0, term(0) / norm) };
    }
    let (mut s, mut ds) = (0.0, 0.0);
    for (j, dj) in d.iter().enumerate() {
        let r = p + 2 * j;
        let k = m + r;
        let half = ((r + m) as i64 - n as i64) / 2;
        let sign = if half.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let w = sign * ratio(m, r) * dj;
        let z = c * xi;
        let jk = bessel_spherical(k as i32, z);
        // j_k'(z) = j_{k−1}(z) − (k+1)/z j_k(z) (and j_0' = −j_1).
        let djk = if k == 0 { -bessel_spherical(1, z) } else { bessel_spherical(k as i32 - 1, z) - (k + 1) as f64 / z * jk };
        s += w * jk;
        ds += w * c * djk;
    }
    let sgn = if oblate { 1.0 } else { -1.0 };
    let base = 1.0 + sgn / (xi * xi);
    let f = base.powf(m as f64 / 2.0);
    let df = if m == 0 { 0.0 } else { (m as f64 / 2.0) * base.powf(m as f64 / 2.0 - 1.0) * (-2.0 * sgn / xi.powi(3)) };
    ((f * s) / norm, (df * s + f * ds) / norm)
}
// ANCHOR_END: radial

/// The prolate radial function of the first kind `R_mn^{(1)}(c, ξ)`, `ξ > 1`, and its
/// derivative (SciPy's `pro_rad1`).
pub fn pro_rad1(m: usize, n: usize, c: f64, xi: f64) -> (f64, f64) {
    radial(m, n, c, xi, false)
}

/// The oblate radial function of the first kind, `ξ ≥ 0`, and its derivative (SciPy's
/// `obl_rad1`).
pub fn obl_rad1(m: usize, n: usize, c: f64, xi: f64) -> (f64, f64) {
    radial(m, n, c, xi, true)
}

// ANCHOR: radial2
/// The coefficients `a_k` of the large-`ξ` expansion `R^{(3)} = R^{(1)} + i R^{(2)} ~ e^{icξ} Σ a_k ξ^{−k−1}`
/// of the outgoing radial solution, from the five-term recurrence that the radial equation
/// `(ξ² − s) R'' + 2ξ R' − (λ − c²ξ² + s m²/(ξ² − s)) R = 0` gives (`s = 1` prolate, `−1` oblate):
/// `2ic j a_j = A₁ a_{j−1} + A₂ a_{j−2} + A₃ a_{j−3} + A₄ a_{j−4} + A₅ a_{j−5}`, started from
/// `a₀ = (−i)^{n+1}/c` so that `R^{(3)} ~ h_n^{(1)}(cξ)`, i.e. `R^{(1)} ~ j_n(cξ)` and
/// `R^{(2)} ~ y_n(cξ)` (Flammer's normalisation). The series diverges, but its smallest term is of
/// the order of `e^{−2cξ}`. Returns `R^{(3)}` and its derivative at `ξ`, or `None` if the terms
/// do not get small enough (`cξ` too small for this `λ`).
fn outgoing(m: usize, n: usize, c: f64, lambda: f64, xi: f64, s: f64) -> Option<(Complex<f64>, Complex<f64>)> {
    let i = Complex::new(0.0, 1.0);
    let a0 = Complex::new(0.0, -1.0).powi(n as i32 + 1) / c;
    let mut a: Vec<Complex<f64>> = vec![a0];
    let (mut f, mut fp) = (a0 / xi, -a0 / (xi * xi));
    let mut previous = f64::INFINITY;
    let at = |a: &[Complex<f64>], j: i64| if j >= 0 { a[j as usize] } else { Complex::new(0.0, 0.0) };
    for j in 1..400i64 {
        let jf = j as f64;
        let a1 = (s * c * c - lambda) + jf * (jf - 1.0);
        let a2 = i * (2.0 * c * s * (2.0 * jf - 3.0));
        let a3 = s * (lambda - s * c * c - (m * m) as f64 - 2.0 * (jf - 2.0) * (jf - 2.0));
        let a4 = i * (-2.0 * c * (jf - 3.0));
        let a5 = (jf - 4.0) * (jf - 3.0);
        let aj = (a1 * at(&a, j - 1) + a2 * at(&a, j - 2) + a3 * at(&a, j - 3) + a4 * at(&a, j - 4) + a5 * at(&a, j - 5)) / (i * (2.0 * c * jf));
        a.push(aj);
        let term = aj / xi.powi(j as i32 + 1);
        let size = term.norm();
        if j > 8 && size > previous {
            // The terms have started to grow: stop at the smallest, if it is small enough.
            return if previous < 1e-16 * f.norm() { Some(finish(c, xi, f, fp)) } else { None };
        }
        previous = size;
        f += term;
        fp += -(jf + 1.0) * aj / xi.powi(j as i32 + 2);
        if size < 1e-17 * f.norm() {
            return Some(finish(c, xi, f, fp));
        }
    }
    None
}

fn finish(c: f64, xi: f64, f: Complex<f64>, fp: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let e = Complex::new(0.0, c * xi).exp();
    (e * f, e * (fp + Complex::new(0.0, c) * f))
}

/// The radial function of the second kind and its derivative by integrating the radial equation
/// inward from where the large-`ξ` expansion of `R^{(3)}` is accurate (`Im R^{(3)} = R^{(2)}`: the
/// real part is `R^{(1)}`, whose asymptotic form is `j_n`, so no phase shift arises). Toward
/// `ξ = 1` the second-kind solution is the dominant one, so the integration is stable. The
/// integrator is Dormand and Prince's embedded 5(4) pair with step control.
fn radial_second(m: usize, n: usize, c: f64, xi: f64, oblate: bool) -> (f64, f64) {
    if n < m || (!oblate && xi <= 1.0) || (oblate && xi < 0.0) || c <= 0.0 || !xi.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let s = if oblate { -1.0 } else { 1.0 };
    let lambda = if oblate { obl_cv(m, n, c) } else { pro_cv(m, n, c) };
    // The starting point: far enough that the expansion converges (2cξ above λ, and at least 30/c).
    let mut x0 = xi.max(30.0 / c).max(lambda.abs() / c);
    let start = loop {
        match outgoing(m, n, c, lambda, x0, s) {
            Some(v) => break v,
            None if x0 < 1e7 => x0 *= 2.0,
            None => return (f64::NAN, f64::NAN),
        }
    };
    let (mut y, mut yp) = (start.0.im, start.1.im);
    if x0 == xi {
        return (y, yp);
    }
    let mm = (m * m) as f64;
    let rhs = |x: f64, y: f64, yp: f64| -> f64 { ((lambda - c * c * x * x + s * mm / (x * x - s)) * y - 2.0 * x * yp) / (x * x - s) };
    // Dormand-Prince 5(4), integrating from x0 down to xi (a negative step).
    let (mut x, mut h) = (x0, -(0.05 / c).min(0.1 * (x0 - xi)));
    let tol = 1e-13;
    let mut guard = 0u64;
    while x > xi {
        guard += 1;
        if guard > 5_000_000 {
            return (f64::NAN, f64::NAN);
        }
        if x + h < xi {
            h = xi - x;
        }
        let f1 = (yp, rhs(x, y, yp));
        let st = |k: &[(f64, f64)], w: &[f64]| (y + h * k.iter().zip(w).map(|(a, b)| a.0 * b).sum::<f64>(), yp + h * k.iter().zip(w).map(|(a, b)| a.1 * b).sum::<f64>());
        let s2 = st(&[f1], &[1.0 / 5.0]);
        let f2 = (s2.1, rhs(x + h / 5.0, s2.0, s2.1));
        let s3 = st(&[f1, f2], &[3.0 / 40.0, 9.0 / 40.0]);
        let f3 = (s3.1, rhs(x + 3.0 * h / 10.0, s3.0, s3.1));
        let s4 = st(&[f1, f2, f3], &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0]);
        let f4 = (s4.1, rhs(x + 4.0 * h / 5.0, s4.0, s4.1));
        let s5 = st(&[f1, f2, f3, f4], &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0]);
        let f5 = (s5.1, rhs(x + 8.0 * h / 9.0, s5.0, s5.1));
        let s6 = st(&[f1, f2, f3, f4, f5], &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0]);
        let f6 = (s6.1, rhs(x + h, s6.0, s6.1));
        let new = st(&[f1, f3, f4, f5, f6], &[35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0]);
        let f7 = (new.1, rhs(x + h, new.0, new.1));
        // The difference between the fifth- and fourth-order results.
        let e = [71.0 / 57600.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0];
        let ks = [f1, f3, f4, f5, f6, f7];
        let err_y = h * ks.iter().zip(&e).map(|(k, w)| k.0 * w).sum::<f64>();
        let err_yp = h * ks.iter().zip(&e).map(|(k, w)| k.1 * w).sum::<f64>();
        let scale_y = tol * (y.abs().max(new.0.abs()) + 1e-300);
        let scale_yp = tol * (yp.abs().max(new.1.abs()) + 1e-300);
        let err = (err_y.abs() / scale_y).max(err_yp.abs() / scale_yp);
        if err <= 1.0 {
            x += h;
            y = new.0;
            yp = new.1;
        }
        let factor = if err == 0.0 { 5.0 } else { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) };
        h *= factor;
        // Near the singular point at ξ = 1 the steps shrink with the distance to it.
        if !oblate {
            h = -h.abs().min(0.5 * (x - 1.0).max(1e-12));
        }
        if x <= xi {
            break;
        }
    }
    (y, yp)
}
// ANCHOR_END: radial2

/// The prolate radial function of the second kind `R_mn^{(2)}(c, ξ)`, `ξ > 1`, and its derivative
/// (SciPy's `pro_rad2`), normalised like Flammer's: `R^{(2)} ~ y_n(cξ)` for large `ξ`.
///
/// Where SciPy's routine is accurate the two agree to about `10⁻¹⁰` (relative); it is not always
/// accurate (see the book entry), and this one satisfies the Wronskian
/// `R^{(1)} R^{(2)\prime} − R^{(1)\prime} R^{(2)} = 1/(c (ξ² − 1))` to the accuracy of `R^{(1)}`.
pub fn pro_rad2(m: usize, n: usize, c: f64, xi: f64) -> (f64, f64) {
    radial_second(m, n, c, xi, false)
}

/// The oblate radial function of the second kind, `ξ ≥ 0`, and its derivative (SciPy's
/// `obl_rad2`); the Wronskian is `1/(c (ξ² + 1))`.
pub fn obl_rad2(m: usize, n: usize, c: f64, xi: f64) -> (f64, f64) {
    radial_second(m, n, c, xi, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Wronskian of the radial functions: `R1 R2' − R1' R2 = 1/(c (ξ² ∓ 1))`.
    fn wronskian(m: usize, n: usize, c: f64, xi: f64, oblate: bool) -> (f64, f64) {
        let (r1, r1p) = radial(m, n, c, xi, oblate);
        let (r2, r2p) = radial_second(m, n, c, xi, oblate);
        (r1 * r2p - r1p * r2, 1.0 / (c * (xi * xi + if oblate { 1.0 } else { -1.0 })))
    }

    #[test]
    fn oblate_radial_function_of_the_first_kind_at_the_origin_is_the_limit() {
        for &(m, n, c) in &[(0usize, 0usize, 1.5f64), (0, 1, 2.0), (0, 2, 0.7), (1, 1, 1.2), (1, 2, 3.0), (2, 2, 1.0), (2, 3, 2.5), (3, 5, 1.8)] {
            let (v0, d0) = obl_rad1(m, n, c, 0.0);
            let h = 1e-6;
            let (v1, d1) = obl_rad1(m, n, c, h);
            assert!(v0.is_finite() && d0.is_finite(), "m={m} n={n} c={c}: {v0} {d0}");
            assert!((v0 - v1).abs() < 1e-5 * (1.0 + v0.abs()), "m={m} n={n} c={c}: value {v0} vs {v1}");
            assert!((d0 - d1).abs() < 1e-4 * (1.0 + d0.abs()), "m={m} n={n} c={c}: derivative {d0} vs {d1}");
        }
        // For m = 0, n = 0, c → 0: R_00(c, 0) → j_0(0) = 1.
        assert!((obl_rad1(0, 0, 1e-3, 0.0).0 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn second_kind_satisfies_the_wronskian_and_matches_scipy() {
        for (m, n, c, xi) in [(0, 0, 1.0, 1.5), (0, 3, 2.0, 1.2), (2, 4, 3.5, 1.05), (1, 2, 0.5, 3.0), (3, 3, 8.0, 1.3), (0, 1, 15.0, 1.01), (4, 7, 2.5, 1.5), (2, 2, 20.0, 2.0)] {
            let (w, want) = wronskian(m, n, c, xi, false);
            assert!((w - want).abs() < 1e-8 * want, "prolate {m} {n} {c} {xi}: {w} vs {want}");
        }
        for (m, n, c, xi) in [(0, 0, 1.0, 0.5), (0, 3, 2.0, 1.2), (2, 4, 3.5, 0.05), (1, 2, 0.5, 3.0), (3, 3, 8.0, 0.3), (0, 1, 15.0, 0.01), (1, 5, 5.0, 0.001)] {
            let (w, want) = wronskian(m, n, c, xi, true);
            assert!((w - want).abs() < 1e-8 * want, "oblate {m} {n} {c} {xi}: {w} vs {want}");
        }
        // Values from SciPy 1.17.1's pro_rad2 and obl_rad2 where they are accurate.
        for (m, n, c, xi, want, oblate) in [(0, 0, 1.0, 1.5, -0.2629632165298937, false), (0, 3, 2.0, 1.2, -2.1318744357685215, false), (1, 2, 0.5, 3.0, -1.4622835690095346, false), (1, 2, 0.5, 3.0, -1.2489707526212206, true)] {
            let (r2, _) = radial_second(m, n, c, xi, oblate);
            assert!((r2 - want).abs() < 1e-9 * want.abs().max(1.0), "{m} {n} {c} {xi}: {r2} vs {want}");
        }
        // At ξ = 0 the oblate second-kind functions are finite.
        assert!(obl_rad2(1, 5, 5.0, 0.0).0.is_finite() && obl_rad2(0, 2, 1.0, 0.0).0.is_finite());
        // R^(2) ~ y_n(cξ) far out.
        let (r2, _) = pro_rad2(0, 2, 1.0, 60.0);
        let y = crate::bessel_functions_spherical::bessel_spherical_y(2, 60.0);
        assert!((r2 - y).abs() < 2e-3, "{r2} {y}");
        assert!(pro_rad2(2, 1, 1.0, 2.0).0.is_nan() && pro_rad2(0, 0, 1.0, 1.0).0.is_nan() && obl_rad2(0, 0, 1.0, -0.1).0.is_nan());
    }

    #[test]
    fn limits_and_ordering() {
        // c → 0: λ = n(n+1) and S → P_n^m.
        assert!((pro_cv(1, 3, 1e-8) - 12.0).abs() < 1e-10);
        let (s, _) = pro_ang1(2, 3, 1e-6, 0.3);
        assert!((s - 15.0 * 0.3 * (1.0 - 0.09)).abs() < 1e-8, "{s}");
        // Prolate values rise and oblate values fall with c; both keep the order in n.
        assert!(pro_cv(0, 2, 3.0) > 6.0 && obl_cv(0, 2, 3.0) < 6.0);
        assert!(pro_cv(1, 2, 5.0) < pro_cv(1, 3, 5.0) && obl_cv(1, 2, 5.0) < obl_cv(1, 3, 5.0));
        // R^(1) behaves like j_n(cξ) for large ξ.
        let (r, _) = pro_rad1(0, 2, 1.0, 60.0);
        let j = crate::bessel_functions_spherical::bessel_spherical(2, 60.0);
        assert!((r - j).abs() < 2e-3, "{r} {j}");
    }
}
