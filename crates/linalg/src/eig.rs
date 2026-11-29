//! Eigendecomposition of general square matrices via the Schur form.
//!
//! 0. Balancing by a diagonal similarity with power-of-two scale factors equalises the row and
//!    column norms (as LAPACK's `geev` does by default); the eigenvectors are scaled back at the end.
//! 1. Householder reflections reduce `A` to upper Hessenberg form `H = Qᴴ A Q`.
//! 2. The shifted QR algorithm drives `H` to the Schur form `T = Zᴴ A Z`:
//!    - real matrices use Francis's implicit double-shift step, in real arithmetic, reaching the
//!      real Schur form (2 × 2 diagonal blocks for complex-conjugate pairs). Each block is then
//!      triangularised by one unitary rotation, giving the complex Schur form;
//!    - complex matrices use single shifts (Wilkinson, with exceptional shifts) and Givens
//!      rotations.
//! 3. Eigenvectors of the triangular `T` follow by back-substitution and are mapped back
//!    through `Z`.
//!
//! The accumulated transformation is stored transposed (`Zᵀ`), so that the rotations, which
//! combine columns of `Z`, update contiguous rows.
//!
//! See the book entry [Symmetric and general eigensolvers](https://jwkunz.github.io/lib_jsl/book/linear_algebra/eigensolvers.html#general-matrices-hessenberg-reduction-and-franciss-algorithm).

use crate::dense::{Mat, axpy_sub, dot_conj, require_square, rows_dot_conj};
use crate::error::{LinalgError, Result};
use crate::scalar::Scalar;
use num_complex::Complex;

type C = Complex<f64>;

/// A complex Givens rotation `G = [[c, s], [−s̄, c]]` with `G [a; b] = [r; 0]`.
#[inline]
fn givens(a: C, b: C) -> (f64, C) {
    let (na, nb) = (a.norm(), b.norm());
    if nb == 0.0 {
        return (1.0, C::new(0.0, 0.0));
    }
    if na == 0.0 {
        return (0.0, b.conj() / nb);
    }
    let r = na.hypot(nb);
    (na / r, (a / na) * b.conj() / r)
}

/// Reduces `h` to upper Hessenberg form in place and returns `Qᵀ` if requested.
fn hessenberg<T: Scalar>(h: &mut Mat<T>, want_q: bool) -> Option<Mat<T>> {
    let n = h.rows;
    let reflectors = if n >= HESSENBERG_BLOCK_MIN { hessenberg_blocked(h) } else { hessenberg_unblocked(h) };
    if !want_q {
        return None;
    }
    let q = crate::reflectors::accumulate(n, &reflectors, 1);
    let mut qt = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            qt.data[j * n + i] = q.data[i * n + j];
        }
    }
    Some(qt)
}

/// Matrices at least this large are reduced to Hessenberg form by blocks.
const HESSENBERG_BLOCK_MIN: usize = 96;
/// The panel width of the blocked reduction.
const HESSENBERG_NB: usize = 32;

// ANCHOR: hessenberg_blocked
/// The blocked reduction to Hessenberg form (LAPACK's `gehrd` with `lahr2` panels). A panel of
/// `nb` columns is reduced one column at a time, but only the panel's own columns are updated, by
/// the reflectors found so far; the reflectors accumulate as `V` (unit lower trapezoidal) and `T`
/// (upper triangular) with `Q = I − V T Vᴴ`, and `Y = A V T` is built alongside. The rest of the
/// matrix is then updated once, by two matrix products: from the right, `A ← A − Y Vᴴ`, and from
/// the left, `A ← (I − V Tᴴ Vᴴ) A`. About half of the work becomes matrix multiplication; the
/// other half is the matrix-vector product `A v` that each column needs.
///
/// Returns the unit reflectors, as the unblocked reduction does.
fn hessenberg_blocked<T: Scalar>(h: &mut Mat<T>) -> Vec<Vec<T>> {
    let n = h.rows;
    let mut reflectors: Vec<Vec<T>> = Vec::with_capacity(n);
    let mut k0 = 0;
    while k0 + 2 < n {
        let nb = HESSENBERG_NB.min(n - 2 - k0);
        let mut vm: Mat<T> = Mat::zeros(n, nb);
        let mut ym: Mat<T> = Mat::zeros(n, nb);
        let mut tm: Mat<T> = Mat::zeros(nb, nb);
        for j in 0..nb {
            let col = k0 + j;
            let mut a: Vec<T> = (0..n).map(|i| h.data[i * n + col]).collect();
            if j > 0 {
                // The column as the earlier reflectors of the panel leave it: from the right, ...
                let vc: Vec<T> = (0..j).map(|p| vm.data[col * nb + p].conj()).collect();
                for (i, ai) in a.iter_mut().enumerate() {
                    let row = &ym.data[i * nb..i * nb + j];
                    let mut sum = T::zero();
                    for p in 0..j {
                        sum += row[p] * vc[p];
                    }
                    *ai -= sum;
                }
                // ... and from the left, (I − V Tᴴ Vᴴ) a on the rows below k0.
                let mut w = vec![T::zero(); j];
                for r in k0 + 1..n {
                    let vr = &vm.data[r * nb..r * nb + j];
                    for p in 0..j {
                        w[p] += vr[p].conj() * a[r];
                    }
                }
                let mut w2 = vec![T::zero(); j];
                for p in 0..j {
                    for q in 0..=p {
                        w2[p] += tm.data[q * nb + p].conj() * w[q];
                    }
                }
                for r in k0 + 1..n {
                    let vr = &vm.data[r * nb..r * nb + j];
                    let mut sum = T::zero();
                    for p in 0..j {
                        sum += vr[p] * w2[p];
                    }
                    a[r] -= sum;
                }
            }
            // The reflector for a[col+1..].
            let m = n - col - 1;
            let x: Vec<T> = a[col + 1..].to_vec();
            let norm = x.iter().map(|v| v.abs_sqr()).sum::<f64>().sqrt();
            let phase = if x[0].abs() > 0.0 { x[0].scale(1.0 / x[0].abs()) } else { T::one() };
            let alpha = phase.scale(-norm);
            let mut v = x;
            v[0] -= alpha;
            let vnorm = v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
            for i in 0..=col {
                h.data[i * n + col] = a[i];
            }
            if norm == 0.0 || vnorm == 0.0 {
                reflectors.push(vec![T::zero(); m]);
                for i in col + 1..n {
                    h.data[i * n + col] = T::zero();
                }
                continue; // V, Y and T keep their zero columns: the reflector is the identity
            }
            v.iter_mut().for_each(|z| *z = z.scale(1.0 / vnorm));
            // I − 2 v vᴴ = I − τ w wᴴ with w = v / v₀ (unit first element) and τ = 2 |v₀|².
            let v0 = v[0];
            let tau = 2.0 * v0.abs_sqr();
            let inv0 = T::one() / v0;
            let w: Vec<T> = v.iter().map(|&z| z * inv0).collect();
            h.data[(col + 1) * n + col] = alpha;
            for i in col + 2..n {
                h.data[i * n + col] = T::zero();
            }
            for (r, &wr) in w.iter().enumerate() {
                vm.data[(col + 1 + r) * nb + j] = wr;
            }
            // y = τ (A w − Y (Vᴴ w)), with A the matrix as it stood when the panel began.
            let wc: Vec<T> = w.iter().map(|z| z.conj()).collect();
            let mut y: Vec<T> = vec![T::zero(); n];
            rows_dot_conj(&h.data, n, col + 1, &wc, &mut y);
            let mut t = vec![T::zero(); j];
            for r in 0..m {
                let vr = &vm.data[(col + 1 + r) * nb..(col + 1 + r) * nb + j];
                for p in 0..j {
                    t[p] += vr[p].conj() * w[r];
                }
            }
            for (i, yi) in y.iter_mut().enumerate() {
                let row = &ym.data[i * nb..i * nb + j];
                let mut sum = T::zero();
                for p in 0..j {
                    sum += row[p] * t[p];
                }
                *yi = (*yi - sum).scale(tau);
                ym.data[i * nb + j] = *yi;
            }
            for p in 0..j {
                let mut sum = T::zero();
                for q in p..j {
                    sum += tm.data[p * nb + q] * t[q];
                }
                tm.data[p * nb + j] = sum.scale(-tau);
            }
            tm.data[j * nb + j] = T::from_complex(Complex::new(tau, 0.0));
            reflectors.push(v);
        }
        let cols = n - (k0 + nb);
        if cols > 0 {
            // Vᴴ, nb × n.
            let mut vh: Mat<T> = Mat::zeros(nb, n);
            for r in 0..n {
                for p in 0..nb {
                    vh.data[p * n + r] = vm.data[r * nb + p].conj();
                }
            }
            let rows_below = n - (k0 + 1);
            // SAFETY: all matrices are distinct buffers (or, for `h`, regions read and written
            // by different calls); strides and extents follow the shapes above.
            unsafe {
                let hp = h.data.as_mut_ptr();
                // From the right: A[:, k0+nb..] −= Y Vᴴ[:, k0+nb..].
                T::gemm_sub(n, nb, cols, ym.data.as_ptr(), nb as isize, 1, vh.data.as_ptr().add(k0 + nb), n as isize, 1, hp.add(k0 + nb), n as isize, 1);
                // From the left: A[k0+1.., k0+nb..] −= V (Tᴴ (Vᴴ A)).
                let mut wn: Mat<T> = Mat::zeros(nb, cols);
                T::gemm_sub(nb, rows_below, cols, vh.data.as_ptr().add(k0 + 1), n as isize, 1, hp.add((k0 + 1) * n + k0 + nb), n as isize, 1, wn.data.as_mut_ptr(), cols as isize, 1);
                // wn = −Vᴴ A; u = Tᴴ Vᴴ A = −Tᴴ wn.
                let mut u: Mat<T> = Mat::zeros(nb, cols);
                for p in 0..nb {
                    for q in 0..=p {
                        let c = -tm.data[q * nb + p].conj();
                        if c == T::zero() {
                            continue;
                        }
                        let (dst, src) = (&mut u.data[p * cols..(p + 1) * cols], &wn.data[q * cols..(q + 1) * cols]);
                        for (d, &sv) in dst.iter_mut().zip(src) {
                            *d += c * sv;
                        }
                    }
                }
                T::gemm_sub(rows_below, nb, cols, vm.data.as_ptr().add((k0 + 1) * nb), nb as isize, 1, u.data.as_ptr(), cols as isize, 1, hp.add((k0 + 1) * n + k0 + nb), n as isize, 1);
            }
        }
        k0 += nb;
    }
    reflectors
}
// ANCHOR_END: hessenberg_blocked

/// The reduction to Hessenberg form one column at a time (the reference for the blocked one).
fn hessenberg_unblocked<T: Scalar>(h: &mut Mat<T>) -> Vec<Vec<T>> {
    let n = h.rows;
    let mut reflectors: Vec<Vec<T>> = Vec::new();
    let mut t = vec![T::zero(); n];
    for k in 0..n.saturating_sub(2) {
        let m = n - k - 1;
        let x: Vec<T> = (k + 1..n).map(|i| h.at(i, k)).collect();
        let norm = x.iter().map(|v| v.abs_sqr()).sum::<f64>().sqrt();
        let phase = if x[0].abs() > 0.0 { x[0].scale(1.0 / x[0].abs()) } else { T::one() };
        let alpha = phase.scale(-norm);
        let mut v = x;
        v[0] -= alpha;
        let vnorm = v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 || vnorm == 0.0 {
            reflectors.push(vec![T::zero(); m]);
            continue;
        }
        v.iter_mut().for_each(|z| *z = z.scale(1.0 / vnorm));
        // H ← (I − 2vvᴴ) H on rows k+1..n (columns k..n): t = vᴴ H, then rows −= 2 v_r t.
        let t = &mut t[..n - k];
        t.fill(T::zero());
        for (r, &vr) in v.iter().enumerate() {
            axpy_sub(t, -vr.conj(), &h.data[(k + 1 + r) * n + k..(k + 2 + r) * n]);
        }
        for (r, &vr) in v.iter().enumerate() {
            axpy_sub(&mut h.data[(k + 1 + r) * n + k..(k + 2 + r) * n], vr.scale(2.0), t);
        }
        // H ← H (I − 2vvᴴ) on columns k+1..n: each row loses 2 (row · v) vᴴ.
        let v_conj: Vec<T> = v.iter().map(|z| z.conj()).collect();
        for row in 0..n {
            let r = &mut h.data[row * n + k + 1..(row + 1) * n];
            let s = dot_conj(r, &v_conj).scale(2.0);
            axpy_sub(r, s, &v_conj);
        }
        *h.at_mut(k + 1, k) = alpha;
        for r in k + 2..n {
            *h.at_mut(r, k) = T::zero();
        }
        reflectors.push(v);
    }
    reflectors
}

/// Rotates rows `i` and `j` of `x`: `(a, b) ← (f(a, b), g(a, b))` elementwise.
#[inline]
fn rotate_rows<T: Copy>(x: &mut Mat<T>, i: usize, j: usize, f: impl Fn(T, T) -> (T, T)) {
    let n = x.cols;
    debug_assert!(i < j);
    let (head, tail) = x.data.split_at_mut(j * n);
    for (a, b) in head[i * n..(i + 1) * n].iter_mut().zip(&mut tail[..n]) {
        (*a, *b) = f(*a, *b);
    }
}

/// The eigenvalue of the trailing 2 × 2 block `[[a, b], [c, d]]` closer to `d`.
fn wilkinson_shift(a: C, b: C, c: C, d: C) -> C {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = (tr * tr * 0.25 - det).sqrt();
    let (l1, l2) = (tr * 0.5 + disc, tr * 0.5 - disc);
    if (l1 - d).norm() < (l2 - d).norm() { l1 } else { l2 }
}

/// Single-shift complex QR on the Hessenberg `t`, to upper triangular form; rotations are
/// accumulated into the rows of `zt`.
fn complex_schur(t: &mut Mat<C>, mut zt: Option<&mut Mat<C>>) -> Result<()> {
    let n = t.rows;
    let mut hi = n;
    let mut iterations = 0usize;
    let mut since_deflation = 0usize;
    let zero = C::new(0.0, 0.0);
    while hi > 1 {
        // Deflate negligible sub-diagonal entries; find the active window [lo, hi).
        let mut lo = hi - 1;
        while lo > 0 {
            let s = t.at(lo - 1, lo - 1).norm() + t.at(lo, lo).norm();
            let scale = if s == 0.0 { 1.0 } else { s };
            if t.at(lo, lo - 1).norm() <= f64::EPSILON * scale {
                *t.at_mut(lo, lo - 1) = zero;
                break;
            }
            lo -= 1;
        }
        if lo == hi - 1 {
            hi -= 1;
            since_deflation = 0;
            continue;
        }
        iterations += 1;
        since_deflation += 1;
        if iterations > 100 * n.max(10) {
            return Err(LinalgError::NoConvergence("the QR eigenvalue iteration"));
        }
        let m = hi - 1;
        let mut mu = wilkinson_shift(t.at(m - 1, m - 1), t.at(m - 1, m), t.at(m, m - 1), t.at(m, m));
        if since_deflation % 11 == 10 {
            // Exceptional shift to break cycles.
            mu = t.at(m, m) + C::new(t.at(m, m - 1).norm() * 0.75, 0.0);
        }
        // One QR step on the window: rotations from H − μI, applied as similarity transforms.
        for k in lo..hi {
            *t.at_mut(k, k) -= mu;
        }
        let mut rotations = Vec::with_capacity(hi - lo - 1);
        for k in lo..hi - 1 {
            let (c, s) = givens(t.at(k, k), t.at(k + 1, k));
            rotations.push((c, s));
            let (head, tail) = t.data.split_at_mut((k + 1) * n);
            for (x, y) in head[k * n + k..].iter_mut().zip(&mut tail[k..n]) {
                (*x, *y) = (*x * c + s * *y, -s.conj() * *x + *y * c);
            }
        }
        for (i, &(c, s)) in rotations.iter().enumerate() {
            let k = lo + i;
            let last = (k + 2).min(hi);
            for row in 0..last {
                let (p, q) = (t.at(row, k), t.at(row, k + 1));
                *t.at_mut(row, k) = p * c + q * s.conj();
                *t.at_mut(row, k + 1) = -p * s + q * c;
            }
            if let Some(zt) = zt.as_deref_mut() {
                rotate_rows(zt, k, k + 1, |p, q| (p * c + q * s.conj(), -p * s + q * c));
            }
        }
        for k in lo..hi {
            *t.at_mut(k, k) += mu;
        }
    }
    Ok(())
}

/// Francis double-shift QR on the real Hessenberg `a`, to real Schur form (after the EISPACK
/// routine `hqr2`, as presented in *Numerical Recipes*). Returns, for each `k`, whether a
/// complex-conjugate 2 × 2 block starts at `(k, k)`.
fn real_schur(a: &mut Mat<f64>, mut zt: Option<&mut Mat<f64>>) -> Result<Vec<bool>> {
    let n = a.rows;
    let mut pair = vec![false; n];
    let anorm: f64 = (0..n).map(|i| a.data[i * n + i.saturating_sub(1)..(i + 1) * n].iter().map(|v| v.abs()).sum::<f64>()).sum();
    let mut shift_total = 0.0;
    let mut hi = n; // the active matrix is rows/columns 0..hi
    let mut its = 0;
    let mut aed_sweeps = 0;
    // Without Z only the active block need be kept up to date (EISPACK's hqr rather than hqr2):
    // entries outside it are never read again.
    let full = zt.is_some();
    let col_end = |nn: usize| if full { n } else { nn + 1 };
    let row_start = |l: usize| if full { 0 } else { l };
    macro_rules! at {
        ($i:expr, $j:expr) => {
            a.data[($i) * n + ($j)]
        };
    }
    while hi > 0 {
        let nn = hi - 1;
        // The lowest negligible sub-diagonal entry splits off the active block l..=nn.
        let mut l = nn;
        while l > 0 {
            let mut s = at!(l - 1, l - 1).abs() + at!(l, l).abs();
            if s == 0.0 {
                s = anorm;
            }
            if at!(l, l - 1).abs() <= f64::EPSILON * s {
                at!(l, l - 1) = 0.0;
                break;
            }
            l -= 1;
        }
        let mut x = at!(nn, nn);
        if l == nn {
            // A single real eigenvalue.
            at!(nn, nn) = x + shift_total;
            hi -= 1;
            its = 0;
            continue;
        }
        let mut y = at!(nn - 1, nn - 1);
        let mut w = at!(nn, nn - 1) * at!(nn - 1, nn);
        if l == nn - 1 {
            // A 2 × 2 block: a real pair (rotated to triangular form) or a complex pair.
            let p = 0.5 * (y - x);
            let q = p * p + w;
            let z = q.abs().sqrt();
            x += shift_total;
            at!(nn, nn) = x;
            at!(nn - 1, nn - 1) = y + shift_total;
            if q >= 0.0 {
                let z = p + z.copysign(p);
                let x = at!(nn, nn - 1);
                let s = x.abs() + z.abs();
                let (p, q) = (x / s, z / s);
                let r = p.hypot(q);
                let (p, q) = (p / r, q / r);
                for j in nn - 1..col_end(nn) {
                    let (u, v) = (at!(nn - 1, j), at!(nn, j));
                    at!(nn - 1, j) = q * u + p * v;
                    at!(nn, j) = q * v - p * u;
                }
                for i in row_start(l)..=nn {
                    let (u, v) = (at!(i, nn - 1), at!(i, nn));
                    at!(i, nn - 1) = q * u + p * v;
                    at!(i, nn) = q * v - p * u;
                }
                if let Some(zt) = zt.as_deref_mut() {
                    rotate_rows(zt, nn - 1, nn, |u, v| (q * u + p * v, q * v - p * u));
                }
                at!(nn, nn - 1) = 0.0;
            } else {
                pair[nn - 1] = true;
            }
            hi -= 2;
            its = 0;
            continue;
        }
        // Large active blocks: aggressive early deflation, then several double-shift sweeps
        // with the window's undeflated eigenvalues as shifts.
        if nn + 1 - l >= AED_MIN {
            aed_sweeps += 1;
            if aed_sweeps > 30 * n {
                return Err(LinalgError::NoConvergence("the Francis QR iteration"));
            }
            let (ns, nw) = aed_parameters(nn + 1 - l);
            let (nd, mut shifts) = aed(a, zt.as_deref_mut(), l, hi, nw, full, &mut pair, shift_total)?;
            hi -= nd;
            if nd > 0 && 100 * nd > 14 * nw {
                continue;
            }
            if shifts.len() > ns / 2 {
                shifts.drain(..shifts.len() - ns / 2);
            }
            let bottom = hi - 1;
            if !shifts.is_empty() && bottom >= l + 2 {
                if bottom + 1 - l >= MULTI_SWEEP_MIN && shifts.len() >= 2 {
                    let list: Vec<(f64, f64, f64)> = shifts.iter().rev().map(|&(sum, prod)| (0.5 * sum, 0.5 * sum, 0.25 * sum * sum - prod)).collect();
                    for group in list.chunks(BULGES) {
                        multi_sweep(a, zt.as_deref_mut(), l, bottom, group, full);
                    }
                } else {
                    for &(sum, prod) in shifts.iter().rev() {
                        let half = 0.5 * sum;
                        sweep(a, zt.as_deref_mut(), l, bottom, half, half, half * half - prod, full);
                    }
                }
                continue;
            }
            // After a deflation the bottom of the active block has moved: start over.
            if nd > 0 {
                continue;
            }
        }
        if its == 60 {
            return Err(LinalgError::NoConvergence("the Francis QR iteration"));
        }
        if its == 10 || its == 20 {
            // Exceptional shift.
            shift_total += x;
            for i in 0..=nn {
                at!(i, i) -= x;
            }
            let s = at!(nn, nn - 1).abs() + at!(nn - 1, nn - 2).abs();
            x = 0.75 * s;
            y = x;
            w = -0.4375 * s * s;
        }
        its += 1;
        sweep(a, zt.as_deref_mut(), l, nn, x, y, w, full);
    }
    // Clear everything below the sub-diagonal, and the sub-diagonal outside 2 × 2 blocks.
    for i in 1..n {
        for j in 0..i {
            if !(j + 1 == i && pair[j]) {
                at!(i, j) = 0.0;
            }
        }
    }
    Ok(pair)
}

/// Active blocks at least this large use aggressive early deflation (LAPACK's `nmin`).
const AED_MIN: usize = 75;

/// The number of shifts per sweep and the deflation window for an active block of size `nh`
/// (LAPACK's `iparmq` defaults).
fn aed_parameters(nh: usize) -> (usize, usize) {
    let ns = if nh < 150 {
        10
    } else if nh < 590 {
        (nh as f64 / (nh as f64).log2().round()) as usize
    } else if nh < 3000 {
        64
    } else {
        128
    };
    let ns = (ns.max(2) / 2) * 2;
    let nw = if nh <= 500 { ns } else { 3 * ns / 2 };
    (ns, nw.min(nh - 1))
}

// ANCHOR: aed
/// Aggressive early deflation (Braman, Byers and Mathias, 2002; LAPACK's `dlaqr2`) on the
/// trailing `nw × nw` window of the active block `l..hi`. The window is reduced to real Schur
/// form `T = Vᵀ W V`; the coupling to the rest is then the *spike* `s Vᵀ e₁`, `s` the sub-diagonal
/// entry above the window. Eigenvalues at the bottom of `T` whose spike entries are negligible
/// have converged and are deflated; the others are moved to the top by block swaps. The window is
/// returned to Hessenberg form and `V` applied to the rest of `H` and to `Z`. Returns the number
/// of deflated eigenvalues and the undeflated ones as shift pairs `(sum, product)`.
#[allow(clippy::too_many_arguments)]
fn aed(a: &mut Mat<f64>, zt: Option<&mut Mat<f64>>, l: usize, hi: usize, nw: usize, full: bool, pair: &mut [bool], shift_total: f64) -> Result<(usize, Vec<(f64, f64)>)> {
    use crate::reorder::{block_eigs, house, reflect_cols, reflect_rows, swap_schur};
    use ndarray::Array2;
    let n = a.rows;
    let kw = l.max(hi - nw);
    let jw = hi - kw;
    let spike_scale = if kw > l { a.data[kw * n + kw - 1] } else { 0.0 };
    let mut win = Mat::<f64>::zeros(jw, jw);
    for i in 0..jw {
        for j in 0..jw {
            // Entries below the sub-diagonal are the sweeps' scratch space (as in EISPACK's
            // hqr), not part of the matrix.
            *win.at_mut(i, j) = if i > j + 1 { 0.0 } else { a.data[(kw + i) * n + kw + j] };
        }
    }
    let (tm, vm, _) = real_schur_unbalanced(&win)?;
    let mut t = Array2::from_shape_fn((jw, jw), |(i, j)| tm.at(i, j));
    let mut v = Array2::from_shape_fn((jw, jw), |(i, j)| vm.at(i, j));
    // Deflation check from the bottom; undeflatable blocks move to position `ilst`.
    let eps = f64::EPSILON;
    let small = f64::MIN_POSITIVE * (n as f64 / eps);
    let mut ns = jw;
    let mut ilst = 0;
    while ilst < ns {
        let two = ns >= 2 && t[(ns - 1, ns - 2)] != 0.0;
        let size = if two { 2 } else { 1 };
        let top = ns - size;
        let deflatable = if two {
            let size_scale = t[(ns - 1, ns - 1)].abs() + t[(ns - 1, ns - 2)].abs().sqrt() * t[(ns - 2, ns - 1)].abs().sqrt();
            let size_scale = if size_scale == 0.0 { spike_scale.abs() } else { size_scale };
            (spike_scale * v[(0, ns - 1)]).abs().max((spike_scale * v[(0, ns - 2)]).abs()) <= small.max(eps * size_scale)
        } else {
            let size_scale = if t[(ns - 1, ns - 1)] == 0.0 { spike_scale.abs() } else { t[(ns - 1, ns - 1)].abs() };
            (spike_scale * v[(0, ns - 1)]).abs() <= small.max(eps * size_scale)
        };
        if deflatable {
            ns -= size;
            continue;
        }
        // Move the block at `top` up to `ilst` by adjacent swaps.
        let mut k = top;
        let mut moved = true;
        while k > ilst {
            let above = if k >= 2 && t[(k - 1, k - 2)] != 0.0 { 2 } else { 1 };
            if !swap_schur(&mut t, &mut v, k - above, above, size) {
                moved = false;
                break;
            }
            k -= above;
        }
        if !moved {
            break;
        }
        ilst += size;
    }
    let nd = jw - ns;
    // The undeflated eigenvalues, as shift pairs.
    let mut shifts = Vec::new();
    let mut reals = Vec::new();
    let mut k = 0;
    while k < ns {
        let two = k + 1 < ns && t[(k + 1, k)] != 0.0;
        let ev = block_eigs(&t, k, if two { 2 } else { 1 });
        if two && ev[0].im != 0.0 {
            shifts.push((2.0 * ev[0].re, ev[0].norm_sqr()));
        } else {
            reals.extend(ev.iter().map(|z| z.re));
        }
        k += if two { 2 } else { 1 };
    }
    for p in reals.chunks(2) {
        if p.len() == 2 {
            shifts.push((p[0] + p[1], p[0] * p[1]));
        }
    }
    if nd == 0 && spike_scale != 0.0 {
        return Ok((0, shifts));
    }
    // The spike, with the deflated part zero; return the undeflated part to Hessenberg form.
    let mut spike: Vec<f64> = (0..jw).map(|i| if i < ns { spike_scale * v[(0, i)] } else { 0.0 }).collect();
    if ns > 1 && spike_scale != 0.0 {
        let (u, beta) = house(&spike[..ns]);
        reflect_rows(&mut t, &u, beta, 0);
        reflect_cols(&mut t, &u, beta, 0);
        reflect_cols(&mut v, &u, beta, 0);
        let s0: f64 = u.iter().zip(&spike).map(|(a, b)| a * b).sum();
        spike[0] -= beta * s0;
        for item in spike.iter_mut().take(ns).skip(1) {
            *item = 0.0;
        }
        for c in 0..ns.saturating_sub(2) {
            let x: Vec<f64> = (c + 1..ns).map(|i| t[(i, c)]).collect();
            let (u, beta) = house(&x);
            reflect_rows(&mut t, &u, beta, c + 1);
            reflect_cols(&mut t, &u, beta, c + 1);
            reflect_cols(&mut v, &u, beta, c + 1);
            for i in c + 2..ns {
                t[(i, c)] = 0.0;
            }
        }
    }
    // Write the window back and apply V to the rest of H and to Z.
    for i in 0..jw {
        for j in 0..jw {
            a.data[(kw + i) * n + kw + j] = if j + 1 < i { 0.0 } else { t[(i, j)] };
        }
    }
    if kw > l {
        for i in 0..jw {
            a.data[(kw + i) * n + kw - 1] = if i == 0 { spike[0] } else { 0.0 };
        }
    }
    let r0 = if full { 0 } else { l };
    // The window's orthogonal factor V, applied to the rest of H (rows above, columns to the
    // right) and to Zᵀ by matrix products.
    let vv: Vec<f64> = (0..jw * jw).map(|x| v[(x / jw, x % jw)]).collect();
    let jwi = jw as isize;
    if kw > r0 {
        let nr = kw - r0;
        let mut tmp = vec![0.0f64; nr * jw];
        // SAFETY: `tmp` and `vv` are separate buffers from `a`; strides follow the shapes.
        unsafe { f64::gemm_sub(nr, jw, jw, a.data.as_ptr().add(r0 * n + kw), n as isize, 1, vv.as_ptr(), jwi, 1, tmp.as_mut_ptr(), jwi, 1) };
        for (r, row) in tmp.chunks_exact(jw).enumerate() {
            for (dst, &x) in a.data[(r0 + r) * n + kw..(r0 + r) * n + hi].iter_mut().zip(row) {
                *dst = -x;
            }
        }
    }
    let c1 = if full { n } else { hi };
    if c1 > hi {
        let nc = c1 - hi;
        let mut tmp = vec![0.0f64; jw * nc];
        // SAFETY: as above (Vᵀ is read as V with its strides swapped).
        unsafe { f64::gemm_sub(jw, jw, nc, vv.as_ptr(), 1, jwi, a.data.as_ptr().add(kw * n + hi), n as isize, 1, tmp.as_mut_ptr(), nc as isize, 1) };
        for (i, row) in tmp.chunks_exact(nc).enumerate() {
            for (dst, &x) in a.data[(kw + i) * n + hi..(kw + i) * n + c1].iter_mut().zip(row) {
                *dst = -x;
            }
        }
    }
    if let Some(zt) = zt {
        let m = zt.cols;
        let mut tmp = vec![0.0f64; jw * m];
        // SAFETY: as above.
        unsafe { f64::gemm_sub(jw, jw, m, vv.as_ptr(), 1, jwi, zt.data.as_ptr().add(kw * m), m as isize, 1, tmp.as_mut_ptr(), m as isize, 1) };
        for (dst, &x) in zt.data[kw * m..hi * m].iter_mut().zip(&tmp) {
            *dst = -x;
        }
    }
    // The deflated eigenvalues are final: mark complex pairs and undo the accumulated shift.
    let mut k = kw + ns;
    while k < hi {
        if k + 1 < hi && a.data[(k + 1) * n + k] != 0.0 {
            pair[k] = true;
            a.data[k * n + k] += shift_total;
            a.data[(k + 1) * n + k + 1] += shift_total;
            k += 2;
        } else {
            a.data[k * n + k] += shift_total;
            k += 1;
        }
    }
    Ok((nd, shifts))
}
// ANCHOR_END: aed

// ANCHOR: sweep
/// One implicit double-shift QR sweep on the active block `l..=nn` (EISPACK's `hqr2` step):
/// the shifts are the roots of `λ² − (x + y)λ + (xy − w)`, i.e. those of the trailing 2 × 2 block
/// when `x`, `y`, `w` are its diagonal and off-diagonal product, or any pair passed by aggressive
/// early deflation. The bulge starts below two consecutive small sub-diagonal entries if possible.
#[allow(clippy::too_many_arguments)]
fn sweep(a: &mut Mat<f64>, mut zt: Option<&mut Mat<f64>>, l: usize, nn: usize, mut x: f64, y: f64, w: f64, full: bool) {
    let n = a.rows;
    let col_end = |nn: usize| if full { n } else { nn + 1 };
    let row_start = |l: usize| if full { 0 } else { l };
    macro_rules! at {
        ($i:expr, $j:expr) => {
            a.data[($i) * n + ($j)]
        };
    }
    // Look for two consecutive small sub-diagonal entries to start the bulge lower.
    let mut m = nn - 2;
    let (mut p, mut q, mut r);
    loop {
        let z = at!(m, m);
        let rr = x - z;
        let s = y - z;
        p = (rr * s - w) / at!(m + 1, m) + at!(m, m + 1);
        q = at!(m + 1, m + 1) - z - rr - s;
        r = at!(m + 2, m + 1);
        let s = p.abs() + q.abs() + r.abs();
        p /= s;
        q /= s;
        r /= s;
        if m == l {
            break;
        }
        let u = at!(m, m - 1).abs() * (q.abs() + r.abs());
        let v = p.abs() * (at!(m - 1, m - 1).abs() + z.abs() + at!(m + 1, m + 1).abs());
        if u <= f64::EPSILON * v {
            break;
        }
        m -= 1;
    }
    for i in m..nn - 1 {
        at!(i + 2, i) = 0.0;
        if i != m {
            at!(i + 2, i - 1) = 0.0;
        }
    }
    // Chase the bulge with 3 × 3 Householder reflections.
    for k in m..nn {
        let last = k + 1 == nn;
        if k != m {
            p = at!(k, k - 1);
            q = at!(k + 1, k - 1);
            r = if last { 0.0 } else { at!(k + 2, k - 1) };
            x = p.abs() + q.abs() + r.abs();
            if x != 0.0 {
                p /= x;
                q /= x;
                r /= x;
            }
        }
        let s = (p * p + q * q + r * r).sqrt().copysign(p);
        if s == 0.0 {
            continue;
        }
        if k == m {
            if l != m {
                at!(k, k - 1) = -at!(k, k - 1);
            }
        } else {
            at!(k, k - 1) = -s * x;
        }
        p += s;
        let (hx, hy, hz) = (p / s, q / s, r / s);
        q /= p;
        r /= p;
        for j in k..col_end(nn) {
            let mut t = at!(k, j) + q * at!(k + 1, j);
            if !last {
                t += r * at!(k + 2, j);
                at!(k + 2, j) -= t * hz;
            }
            at!(k + 1, j) -= t * hy;
            at!(k, j) -= t * hx;
        }
        for i in row_start(l)..=nn.min(k + 3) {
            let mut t = hx * at!(i, k) + hy * at!(i, k + 1);
            if !last {
                t += hz * at!(i, k + 2);
                at!(i, k + 2) -= t * r;
            }
            at!(i, k + 1) -= t * q;
            at!(i, k) -= t;
        }
        if let Some(zt) = zt.as_deref_mut() {
            let rows = if last { 2 } else { 3 };
            let block = &mut zt.data[k * n..(k + rows) * n];
            let (r0, rest) = block.split_at_mut(n);
            let (r1, r2) = rest.split_at_mut(n);
            for i in 0..n {
                let mut t = hx * r0[i] + hy * r1[i];
                if !last {
                    t += hz * r2[i];
                    r2[i] -= t * r;
                }
                r1[i] -= t * q;
                r0[i] -= t;
            }
        }
    }
}
// ANCHOR_END: sweep

/// Active blocks at least this large chase their bulges together (see [`multi_sweep`]).
const MULTI_SWEEP_MIN: usize = 120;
/// The number of bulges chased together.
const BULGES: usize = 8;
/// The distance between consecutive bulges; reflector `k` of a sweep may run once the previous
/// sweep has finished reflector `k + 4`, which keeps the rows and columns they touch disjoint.
const SPACING: usize = 4;
/// The number of positions each bulge advances between two updates of the rest of the matrix.
const CHUNK: usize = 32;

// ANCHOR: multi_sweep
/// Several implicit double-shift sweeps at once (the idea of LAPACK's `laqr5`). Sweep `s` is the
/// one [`sweep`] would do with shifts `shifts[s] = (x, y, w)`, after the sweeps before it; its
/// reflector at row `k` may run as soon as the previous sweep has passed row `k + 4`, so the
/// bulges follow each other four rows apart, `SPACING`, along the diagonal. They advance in
/// chunks. Within a chunk every reflector is applied only inside a window of rows and columns
/// (the entries the next reflectors read), and the product `Q` of the chunk's reflectors is
/// accumulated on the window; the rest of the matrix and `Zᵀ` are then updated with three matrix
/// products by `Q`, where applying the reflectors one by one would stream through the whole
/// matrix three times for each of them.
///
/// Unlike [`sweep`], every bulge starts at the top of the active block `l..=nn`.
#[allow(clippy::too_many_arguments)]
fn multi_sweep(a: &mut Mat<f64>, mut zt: Option<&mut Mat<f64>>, l: usize, nn: usize, shifts: &[(f64, f64, f64)], full: bool) {
    let n = a.rows;
    let ce = if full { n } else { nn + 1 };
    let rs = if full { 0 } else { l };
    macro_rules! at {
        ($i:expr, $j:expr) => {
            a.data[($i) * n + ($j)]
        };
    }
    // The fill below the sub-diagonal that earlier sweeps leave behind.
    for i in l..nn - 1 {
        at!(i + 2, i) = 0.0;
        if i != l {
            at!(i + 2, i - 1) = 0.0;
        }
    }
    let m = shifts.len();
    let ramp = SPACING * (m - 1);
    let mut tau0 = l;
    while tau0 < nn + ramp {
        let kmin = l.max(tau0.saturating_sub(ramp));
        let kmax = (nn - 1).min(tau0 + CHUNK - 1);
        if kmin > kmax {
            tau0 += CHUNK;
            continue;
        }
        let w0 = l.max(kmin.saturating_sub(1));
        let w1 = (nn + 1).min(kmax + 4);
        let w = w1 - w0;
        let mut q_acc = Mat::<f64>::identity(w);
        for tau in tau0..tau0 + CHUNK {
            for (si, &(sx, sy, sw)) in shifts.iter().enumerate() {
                let Some(k) = tau.checked_sub(SPACING * si) else { continue };
                if k < l || k >= nn {
                    continue;
                }
                let last = k + 1 == nn;
                let (mut p, mut q, mut r, x);
                if k == l {
                    let z = at!(l, l);
                    let (rr, ss) = (sx - z, sy - z);
                    p = (rr * ss - sw) / at!(l + 1, l) + at!(l, l + 1);
                    q = at!(l + 1, l + 1) - z - rr - ss;
                    r = at!(l + 2, l + 1);
                    x = p.abs() + q.abs() + r.abs();
                    p /= x;
                    q /= x;
                    r /= x;
                } else {
                    p = at!(k, k - 1);
                    q = at!(k + 1, k - 1);
                    r = if last { 0.0 } else { at!(k + 2, k - 1) };
                    at!(k + 1, k - 1) = 0.0;
                    if !last {
                        at!(k + 2, k - 1) = 0.0;
                    }
                    x = p.abs() + q.abs() + r.abs();
                    if x != 0.0 {
                        p /= x;
                        q /= x;
                        r /= x;
                    }
                }
                let sgn = (p * p + q * q + r * r).sqrt().copysign(p);
                if sgn == 0.0 {
                    continue;
                }
                if k != l {
                    at!(k, k - 1) = -sgn * x;
                }
                p += sgn;
                let (hx, hy, hz) = (p / sgn, q / sgn, r / sgn);
                q /= p;
                r /= p;
                for j in k..w1 {
                    let mut t = at!(k, j) + q * at!(k + 1, j);
                    if !last {
                        t += r * at!(k + 2, j);
                        at!(k + 2, j) -= t * hz;
                    }
                    at!(k + 1, j) -= t * hy;
                    at!(k, j) -= t * hx;
                }
                for i in w0..=nn.min(k + 3) {
                    let mut t = hx * at!(i, k) + hy * at!(i, k + 1);
                    if !last {
                        t += hz * at!(i, k + 2);
                        at!(i, k + 2) -= t * r;
                    }
                    at!(i, k + 1) -= t * q;
                    at!(i, k) -= t;
                }
                // Q ← Q P.
                let kk = k - w0;
                for row in q_acc.data.chunks_exact_mut(w) {
                    let mut t = hx * row[kk] + hy * row[kk + 1];
                    if !last {
                        t += hz * row[kk + 2];
                        row[kk + 2] -= t * r;
                    }
                    row[kk + 1] -= t * q;
                    row[kk] -= t;
                }
            }
        }
        // The rest of the matrix and Zᵀ: rows w0..w1 ← Qᵀ ·, and columns w0..w1 ← · Q.
        let wi = w as isize;
        let rest = ce.saturating_sub(w1);
        if rest > 0 {
            let mut tmp = vec![0.0f64; w * rest];
            // SAFETY: `tmp` and `q_acc` are separate buffers from `a`; strides follow the shapes
            // (Qᵀ is read as Q with its strides swapped).
            unsafe { f64::gemm_sub(w, w, rest, q_acc.data.as_ptr(), 1, wi, a.data.as_ptr().add(w0 * n + w1), n as isize, 1, tmp.as_mut_ptr(), rest as isize, 1) };
            for (r, row) in tmp.chunks_exact(rest).enumerate() {
                for (dst, &v) in a.data[(w0 + r) * n + w1..(w0 + r) * n + ce].iter_mut().zip(row) {
                    *dst = -v;
                }
            }
        }
        let top = w0 - rs;
        if top > 0 {
            let mut tmp = vec![0.0f64; top * w];
            // SAFETY: as above.
            unsafe { f64::gemm_sub(top, w, w, a.data.as_ptr().add(rs * n + w0), n as isize, 1, q_acc.data.as_ptr(), wi, 1, tmp.as_mut_ptr(), wi, 1) };
            for (r, row) in tmp.chunks_exact(w).enumerate() {
                for (dst, &v) in a.data[(rs + r) * n + w0..(rs + r) * n + w1].iter_mut().zip(row) {
                    *dst = -v;
                }
            }
        }
        if let Some(zt) = zt.as_deref_mut() {
            let mut tmp = vec![0.0f64; w * n];
            // SAFETY: as above.
            unsafe { f64::gemm_sub(w, w, n, q_acc.data.as_ptr(), 1, wi, zt.data.as_ptr().add(w0 * n), n as isize, 1, tmp.as_mut_ptr(), n as isize, 1) };
            for (dst, &v) in zt.data[w0 * n..w1 * n].iter_mut().zip(&tmp) {
                *dst = -v;
            }
        }
        tau0 += CHUNK;
    }
}
// ANCHOR_END: multi_sweep

/// Triangularises each complex-conjugate 2 × 2 block of a real Schur form with one unitary
/// rotation `G = [x, x^⊥]`, `x` the unit eigenvector of the block, turning it into the complex
/// Schur form.
fn complexify(a: &Mat<f64>, pair: &[bool], zt: Option<&Mat<f64>>) -> (Mat<C>, Option<Mat<C>>) {
    let n = a.rows;
    let to_c = |m: &Mat<f64>| Mat { rows: m.rows, cols: m.cols, data: m.data.iter().map(|&v| C::new(v, 0.0)).collect() };
    let mut t = to_c(a);
    let mut zt = zt.map(to_c);
    for k in (0..n).filter(|&k| pair[k]) {
        let (a, b, c, d) = (t.at(k, k), t.at(k, k + 1), t.at(k + 1, k), t.at(k + 1, k + 1));
        let half = (a - d) * 0.5;
        let lambda = (a + d) * 0.5 + (half * half + b * c).sqrt();
        let (x0, x1) = (b, lambda - a);
        let norm = (x0.norm_sqr() + x1.norm_sqr()).sqrt();
        let (x0, x1) = (x0 / norm, x1 / norm);
        // T ← Gᴴ T on rows k, k+1; T ← T G and Z ← Z G on columns k, k+1.
        let (h0, h1) = (x0.conj(), x1.conj());
        let right = move |u: C, v: C| (u * x0 + v * x1, v * h0 - u * h1);
        let (head, tail) = t.data.split_at_mut((k + 1) * n);
        for (u, v) in head[k * n + k..].iter_mut().zip(&mut tail[k..n]) {
            (*u, *v) = (h0 * *u + h1 * *v, x0 * *v - x1 * *u);
        }
        for i in 0..=k + 1 {
            let (u, v) = right(t.at(i, k), t.at(i, k + 1));
            *t.at_mut(i, k) = u;
            *t.at_mut(i, k + 1) = v;
        }
        if let Some(zt) = zt.as_mut() {
            rotate_rows(zt, k, k + 1, right);
        }
        *t.at_mut(k + 1, k) = C::new(0.0, 0.0);
    }
    (t, zt)
}

/// The Schur form, `Zᵀ` if requested, and the balancing scale factors.
type BalancedSchur = (Mat<C>, Option<Mat<C>>, Vec<f64>);

// ANCHOR: balance
/// Balances `a` in place by a diagonal similarity `D⁻¹ A D` (Parlett and Reinsch, 1969, as in
/// LAPACK's `gebal`), so that each row and the matching column have similar norms; returns `D`.
/// The scale factors are powers of two, so the eigenvalues are unchanged exactly, while the
/// rounding errors of the QR iteration, proportional to `‖A‖`, can shrink by many orders of
/// magnitude (companion matrices of polynomials with widely ranging coefficients are the classic
/// case). An eigenvector `v` of the balanced matrix is `D v` for the original.
fn balance<T: Scalar>(a: &mut Mat<T>) -> Vec<f64> {
    let n = a.rows;
    let mut d = vec![1.0f64; n];
    let mut converged = false;
    while !converged {
        converged = true;
        for i in 0..n {
            let (mut c, mut r) = (0.0f64, 0.0f64);
            for j in (0..n).filter(|&j| j != i) {
                c += a.at(j, i).abs();
                r += a.at(i, j).abs();
            }
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let (s, mut f) = (c + r, 1.0f64);
            let (mut c2, mut r2) = (c, r);
            while c2 < r2 / 2.0 {
                (c2, r2, f) = (c2 * 2.0, r2 / 2.0, f * 2.0);
            }
            while c2 >= r2 * 2.0 {
                (c2, r2, f) = (c2 / 2.0, r2 * 2.0, f / 2.0);
            }
            // Rescale only if it reduces the row-plus-column norm noticeably.
            if c2 + r2 < 0.95 * s {
                converged = false;
                d[i] *= f;
                for j in 0..n {
                    *a.at_mut(i, j) = a.at(i, j).scale(1.0 / f);
                    *a.at_mut(j, i) = a.at(j, i).scale(f);
                }
            }
        }
    }
    d
}
// ANCHOR_END: balance

/// The complex Schur form `T` (upper triangular) of the balanced matrix, `Zᵀ` if requested, and
/// the balancing scale factors.
fn schur<T: Scalar>(a: &Mat<T>, want_z: bool) -> Result<BalancedSchur> {
    require_square(a.rows, a.cols)?;
    let mut a = Mat { rows: a.rows, cols: a.cols, data: a.data.clone() };
    let d = balance(&mut a);
    let (t, zt) = schur_balanced(&a, want_z)?;
    Ok((t, zt, d))
}

fn schur_balanced<T: Scalar>(a: &Mat<T>, want_z: bool) -> Result<(Mat<C>, Option<Mat<C>>)> {
    if T::IS_COMPLEX {
        let mut t = Mat { rows: a.rows, cols: a.cols, data: a.data.iter().map(|v| v.to_complex()).collect() };
        let mut zt = hessenberg(&mut t, want_z);
        complex_schur(&mut t, zt.as_mut())?;
        Ok((t, zt))
    } else {
        let mut h = Mat { rows: a.rows, cols: a.cols, data: a.data.iter().map(|v| v.re()).collect() };
        let mut zt = hessenberg(&mut h, want_z);
        let pair = real_schur(&mut h, zt.as_mut())?;
        Ok(complexify(&h, &pair, zt.as_ref()))
    }
}

/// The complex Schur form `A = Z T Zᴴ` of the matrix itself (no balancing, so that `Z` is
/// unitary): `T` upper triangular with the eigenvalues on its diagonal.
pub(crate) fn schur_unbalanced<T: Scalar>(a: &Mat<T>) -> Result<(Mat<C>, Mat<C>)> {
    require_square(a.rows, a.cols)?;
    let (t, zt) = schur_balanced(a, true)?;
    let zt = zt.expect("Z requested");
    let n = t.rows;
    let mut z = Mat::<C>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            *z.at_mut(i, j) = zt.at(j, i);
        }
    }
    Ok((t, z))
}

/// The real Schur form `A = Z T Zᵀ` of a real matrix without balancing: `T` quasi upper
/// triangular, with `pair[k]` marking the first row of each 2 × 2 block of complex conjugate
/// eigenvalues, and `Z` orthogonal.
pub(crate) fn real_schur_unbalanced(a: &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>, Vec<bool>)> {
    require_square(a.rows, a.cols)?;
    let mut h = a.clone();
    let mut zt = hessenberg(&mut h, true).expect("Z requested");
    let pair = real_schur(&mut h, Some(&mut zt))?;
    let n = h.rows;
    let mut z = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            *z.at_mut(i, j) = zt.at(j, i);
        }
    }
    Ok((h, z, pair))
}

/// The eigenvalues, in Schur order.
pub(crate) fn eigvals<T: Scalar>(a: &Mat<T>) -> Result<Vec<C>> {
    let (t, _, _) = schur(a, false)?;
    Ok((0..t.rows).map(|i| t.at(i, i)).collect())
}

// ANCHOR: eig_real
/// Eigenvalues and unit-norm eigenvectors of a real matrix, without leaving real arithmetic until
/// the end (LAPACK's `geev`): the eigenvectors of the quasi-triangular Schur factor `T` by back
/// substitution through its 1 × 1 and 2 × 2 diagonal blocks (a real vector for a real eigenvalue,
/// a complex one for the first of a conjugate pair), and the products `Z X` as real matrix
/// multiplications on the real and imaginary parts. A conjugate pair's eigenvalues come with the
/// positive imaginary part first.
fn eig_real(a: &Mat<f64>) -> Result<(Vec<C>, Mat<C>)> {
    require_square(a.rows, a.cols)?;
    let n = a.rows;
    let mut h = a.clone();
    let d = balance(&mut h);
    let mut zt = hessenberg(&mut h, true).expect("Z requested");
    let pair = real_schur(&mut h, Some(&mut zt))?;
    let t = &h;
    let norm = t.data.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
    let small = f64::EPSILON * norm;
    let guard = |z: C| if z.norm() < small { C::new(small, 0.0) } else { z };
    // The eigenvalues.
    let mut values = vec![C::new(0.0, 0.0); n];
    let mut k = 0;
    while k < n {
        if pair[k] {
            let (p, q, r, s) = (t.at(k, k), t.at(k, k + 1), t.at(k + 1, k), t.at(k + 1, k + 1));
            let half = (p - s) * 0.5;
            let im = (-(half * half + q * r)).max(0.0).sqrt();
            values[k] = C::new((p + s) * 0.5, im);
            values[k + 1] = C::new((p + s) * 0.5, -im);
            k += 2;
        } else {
            values[k] = C::new(t.at(k, k), 0.0);
            k += 1;
        }
    }
    // Eigenvectors of T, as rows of Xᵗ: row k is the real vector for a real eigenvalue, and the
    // real part (row k) and imaginary part (row k + 1) of the vector of a pair's first eigenvalue.
    let mut xt = Mat::<f64>::zeros(n, n);
    let mut k = 0;
    while k < n {
        if !pair[k] {
            let lambda = t.at(k, k);
            let x = &mut xt.data[k * n..(k + 1) * n];
            x[k] = 1.0;
            let mut j = k as isize - 1;
            while j >= 0 {
                let ju = j as usize;
                let (j0, size) = if ju > 0 && pair[ju - 1] { (ju - 1, 2) } else { (ju, 1) };
                let row_sum = |i: usize, x: &[f64]| (j0 + size..=k).map(|m| t.at(i, m) * x[m]).sum::<f64>();
                if size == 1 {
                    let mut den = t.at(j0, j0) - lambda;
                    if den.abs() < small {
                        den = small;
                    }
                    x[j0] = -row_sum(j0, x) / den;
                } else {
                    let (r0, r1) = (-row_sum(j0, x), -row_sum(j0 + 1, x));
                    let (a00, a01, a10, a11) = (t.at(j0, j0) - lambda, t.at(j0, j0 + 1), t.at(j0 + 1, j0), t.at(j0 + 1, j0 + 1) - lambda);
                    let mut det = a00 * a11 - a01 * a10;
                    if det.abs() < small * small {
                        det = small * small;
                    }
                    x[j0] = (r0 * a11 - a01 * r1) / det;
                    x[j0 + 1] = (a00 * r1 - a10 * r0) / det;
                }
                j = j0 as isize - 1;
            }
            k += 1;
        } else {
            let lambda = values[k];
            let (p, q) = (t.at(k, k), t.at(k, k + 1));
            let mut x = vec![C::new(0.0, 0.0); n];
            x[k] = C::new(q, 0.0);
            x[k + 1] = C::new(lambda.re - p, lambda.im);
            let top = k + 1;
            let mut j = k as isize - 1;
            while j >= 0 {
                let ju = j as usize;
                let (j0, size) = if ju > 0 && pair[ju - 1] { (ju - 1, 2) } else { (ju, 1) };
                let row_sum = |i: usize, x: &[C]| (j0 + size..=top).fold(C::new(0.0, 0.0), |s, m| s + x[m] * t.at(i, m));
                if size == 1 {
                    x[j0] = -row_sum(j0, &x) / guard(C::new(t.at(j0, j0), 0.0) - lambda);
                } else {
                    let (r0, r1) = (-row_sum(j0, &x), -row_sum(j0 + 1, &x));
                    let (a00, a01, a10, a11) = (C::new(t.at(j0, j0), 0.0) - lambda, C::new(t.at(j0, j0 + 1), 0.0), C::new(t.at(j0 + 1, j0), 0.0), C::new(t.at(j0 + 1, j0 + 1), 0.0) - lambda);
                    let det = guard(a00 * a11 - a01 * a10);
                    x[j0] = (r0 * a11 - a01 * r1) / det;
                    x[j0 + 1] = (a00 * r1 - a10 * r0) / det;
                }
                j = j0 as isize - 1;
            }
            for (m, z) in x.iter().enumerate() {
                xt.data[k * n + m] = z.re;
                xt.data[(k + 1) * n + m] = z.im;
            }
            k += 2;
        }
    }
    // W = −Z X, a real matrix product (Zᵀ and Xᵗ are read through transposed strides).
    let mut w = Mat::<f64>::zeros(n, n);
    if n > 0 {
        let n_ = n as isize;
        // SAFETY: three distinct n × n buffers; (rs, cs) = (1, n) reads Zᵀ as Z and Xᵗ as X.
        unsafe { f64::gemm_sub(n, n, n, zt.data.as_ptr(), 1, n_, xt.data.as_ptr(), 1, n_, w.data.as_mut_ptr(), n_, 1) };
    }
    // Undo the balancing, normalise, and assemble the complex eigenvectors.
    let mut vectors = Mat::<C>::zeros(n, n);
    let mut k = 0;
    while k < n {
        if pair[k] {
            let mut sq = 0.0;
            for i in 0..n {
                let (re, im) = (-w.data[i * n + k] * d[i], -w.data[i * n + k + 1] * d[i]);
                sq += re * re + im * im;
            }
            let s = if sq > 0.0 { 1.0 / sq.sqrt() } else { 1.0 };
            for i in 0..n {
                let v = C::new(-w.data[i * n + k] * d[i] * s, -w.data[i * n + k + 1] * d[i] * s);
                vectors.data[i * n + k] = v;
                vectors.data[i * n + k + 1] = v.conj();
            }
            k += 2;
        } else {
            let sq: f64 = (0..n).map(|i| (w.data[i * n + k] * d[i]).powi(2)).sum();
            let s = if sq > 0.0 { 1.0 / sq.sqrt() } else { 1.0 };
            for i in 0..n {
                vectors.data[i * n + k] = C::new(-w.data[i * n + k] * d[i] * s, 0.0);
            }
            k += 1;
        }
    }
    Ok((values, vectors))
}
// ANCHOR_END: eig_real

/// Eigenvalues (in Schur order) and unit-norm eigenvectors as columns.
pub(crate) fn eig<T: Scalar>(a: &Mat<T>) -> Result<(Vec<C>, Mat<C>)> {
    if !T::IS_COMPLEX {
        let real = Mat { rows: a.rows, cols: a.cols, data: a.data.iter().map(|v| v.re()).collect() };
        return eig_real(&real);
    }
    let (t, zt, d) = schur(a, true)?;
    let zt = zt.expect("Z requested");
    let n = t.rows;
    let values: Vec<C> = (0..n).map(|i| t.at(i, i)).collect();
    let norm = t.data.iter().fold(0.0f64, |m, v| m.max(v.norm())).max(f64::MIN_POSITIVE);
    let small = f64::EPSILON * norm;
    // Eigenvectors of T by back-substitution (y_k = 1, y_j = 0 for j > k), stored as rows of Yᵀ.
    let mut yt = Mat::<C>::zeros(n, n);
    for k in 0..n {
        let lambda = values[k];
        let y = &mut yt.data[k * n..(k + 1) * n];
        y[k] = C::new(1.0, 0.0);
        for j in (0..k).rev() {
            let row = &t.data[j * n + j + 1..j * n + k + 1];
            let s = row.iter().zip(&y[j + 1..=k]).fold(C::new(0.0, 0.0), |s, (&a, &b)| s + a * b);
            let mut denom = t.at(j, j) - lambda;
            if denom.norm() < small {
                denom = C::new(small, 0.0);
            }
            y[j] = -s / denom;
        }
    }
    // V = Z Y with the matrix-multiply kernel, reading both factors through transposed strides.
    let mut vectors = Mat::<C>::zeros(n, n);
    if n > 0 {
        let n_ = n as isize;
        // SAFETY: three distinct n × n buffers; (rs, cs) = (1, n) reads Zᵀ as Z and Yᵀ as Y.
        // C ← C − Z (−Y): the sign is folded into the result below.
        unsafe { C::gemm_sub(n, n, n, zt.data.as_ptr(), 1, n_, yt.data.as_ptr(), 1, n_, vectors.data.as_mut_ptr(), n_, 1) };
    }
    // Undo the balancing: the eigenvectors of A are D times those of D⁻¹ A D.
    for (row, &di) in vectors.data.chunks_exact_mut(n.max(1)).zip(&d) {
        row.iter_mut().for_each(|v| *v = v.scale(di));
    }
    let mut norms = vec![0.0f64; n];
    for row in vectors.data.chunks_exact(n.max(1)) {
        for (s, v) in norms.iter_mut().zip(row) {
            *s += v.norm_sqr();
        }
    }
    // The product above is −Z Y; flip the sign while normalising.
    let scales: Vec<f64> = norms.iter().map(|&s| if s > 0.0 { -1.0 / s.sqrt() } else { -1.0 }).collect();
    for row in vectors.data.chunks_exact_mut(n.max(1)) {
        for (v, &s) in row.iter_mut().zip(&scales) {
            *v = v.scale(s);
        }
    }
    Ok((values, vectors))
}


#[cfg(test)]
mod hessenberg_tests {
    use super::*;

    fn rnd(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    fn check<T: Scalar>(n: usize, mut make: impl FnMut() -> T) {
        let a = Mat { rows: n, cols: n, data: (0..n * n).map(|_| make()).collect::<Vec<T>>() };
        let (mut hb, mut hu) = (a.clone(), a.clone());
        let rb = hessenberg_blocked(&mut hb);
        let ru = hessenberg_unblocked(&mut hu);
        assert_eq!(rb.len(), ru.len());
        let diff = hb.data.iter().zip(&hu.data).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max);
        assert!(diff < 1e-9, "n = {n}: blocked and unblocked differ by {diff}");
        // Hessenberg form.
        for i in 2..n {
            for j in 0..i - 1 {
                assert_eq!(hb.data[i * n + j].abs(), 0.0);
            }
        }
    }

    #[test]
    fn blocked_reduction_equals_the_unblocked_one() {
        let mut s = 5u64;
        for n in [3, 4, 33, 34, 35, 97, 130, 200] {
            check::<f64>(n, || rnd(&mut s));
            check::<C>(n, || C::new(rnd(&mut s), rnd(&mut s)));
        }
    }
}

#[cfg(test)]
mod eig_real_tests {
    use super::*;

    #[test]
    fn real_eigenvectors_satisfy_the_eigenvalue_equation() {
        let mut s = 11u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for n in [1, 2, 3, 5, 12, 40, 101, 150] {
            let a = Mat { rows: n, cols: n, data: (0..n * n).map(|_| rnd()).collect::<Vec<f64>>() };
            let (vals, vecs) = eig_real(&a).unwrap();
            let mut pairs = 0;
            for k in 0..n {
                let mut res = 0.0f64;
                let mut nrm = 0.0f64;
                for i in 0..n {
                    let av: C = (0..n).map(|j| vecs.at(j, k) * a.at(i, j)).sum();
                    res = res.max((av - vals[k] * vecs.at(i, k)).norm());
                    nrm += vecs.at(i, k).norm_sqr();
                }
                assert!((nrm - 1.0).abs() < 1e-12);
                assert!(res < 1e-9, "n = {n}, k = {k}: residual {res}");
                if vals[k].im > 0.0 {
                    pairs += 1;
                    assert!((vals[k + 1] - vals[k].conj()).norm() == 0.0);
                }
            }
            if n >= 12 {
                assert!(pairs > 0);
            }
        }
    }
}

#[cfg(test)]
mod multi_sweep_tests {
    use super::*;

    #[test]
    fn pipelined_sweeps_equal_the_sequential_ones() {
        let mut st = 3u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for &(n, nsh) in &[(40usize, 3usize), (130, 5), (300, 14), (301, 1)] {
            let mut a = Mat { rows: n, cols: n, data: (0..n * n).map(|_| rnd()).collect::<Vec<f64>>() };
            let mut zt = hessenberg(&mut a, true).unwrap();
            for i in 2..n {
                for j in 0..i - 1 {
                    a.data[i * n + j] = 0.0;
                }
            }
            let shifts: Vec<(f64, f64, f64)> = (0..nsh).map(|i| (0.1 * i as f64 - 0.3, 0.1 * i as f64 - 0.3, 0.05 + 0.02 * i as f64)).collect();
            let (mut a1, mut z1) = (a.clone(), zt.clone());
            for &(x, y, w) in &shifts {
                sweep(&mut a1, Some(&mut z1), 0, n - 1, x, y, w, true);
            }
            let mut a2 = a.clone();
            multi_sweep(&mut a2, Some(&mut zt), 0, n - 1, &shifts, true);
            let mut diff = 0.0f64;
            for i in 0..n {
                for j in i.saturating_sub(1)..n {
                    diff = diff.max((a1.at(i, j) - a2.at(i, j)).abs());
                }
            }
            let zdiff = z1.data.iter().zip(&zt.data).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(diff < 1e-10 && zdiff < 1e-10, "n = {n}, {nsh} shifts: A differs by {diff}, Z by {zdiff}");
        }
    }
}
