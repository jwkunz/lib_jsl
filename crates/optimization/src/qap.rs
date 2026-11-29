//! The quadratic assignment problem (SciPy's `quadratic_assignment`): find the permutation `p`
//! minimising `Σᵢⱼ A[i][j] B[p(i)][p(j)]`, by Vogelstein et al.'s Fast Approximate QAP or by 2-opt
//! local search.
//!
//! See the book entry [Global and combinatorial optimisation](https://jwkunz.github.io/lib_jsl/book/optimization/shgo-qap.html).

use crate::assignment::linear_sum_assignment;
use lib_jsl_core::ErrorsJSL;
use ndarray::Array2;

/// The method of [`quadratic_assignment`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum QapMethod {
    /// Fast Approximate QAP: Frank-Wolfe on the doubly stochastic relaxation from the
    /// barycentre, then projected to the nearest permutation (SciPy's default `faq`, with
    /// `maxiter` and `tol`).
    Faq { maxiter: usize, tol: f64 },
    /// 2-opt from the given starting permutation (identity if empty): repeatedly apply the first
    /// improving swap in the order `(0,0), (0,1), …, (n−1,n−1)` (SciPy's `2opt`).
    TwoOpt { initial: Vec<usize> },
    /// FAQ with the options of [`FaqOptions`]: iteration limits and seeds (`partial_match`). It
    /// is deterministic: `shuffle_input` and a randomised start need a random source, which only
    /// [`quadratic_assignment_seeded`] takes.
    FaqWith(FaqOptions),
}

impl Default for QapMethod {
    fn default() -> Self {
        QapMethod::Faq { maxiter: 30, tol: 0.03 }
    }
}

/// The result of [`quadratic_assignment`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QapResult {
    /// `col_ind`: node `i` of `A` is matched to node `perm[i]` of `B`.
    pub perm: Vec<usize>,
    /// `Σᵢⱼ A[i][j] B[perm[i]][perm[j]]`.
    pub fun: f64,
    pub nit: usize,
}

/// `Σᵢⱼ A[i][j] B[p(i)][p(j)]`.
pub fn qap_score(a: &Array2<f64>, b: &Array2<f64>, perm: &[usize]) -> f64 {
    let n = perm.len();
    (0..n).map(|i| (0..n).map(|j| a[(i, j)] * b[(perm[i], perm[j])]).sum::<f64>()).sum()
}

// ANCHOR: qap
/// Solves (approximately: the problem is NP-hard) `min_p Σᵢⱼ A[i][j] B[p(i)][p(j)]` over
/// permutations, or the maximum with `maximize` (SciPy's `quadratic_assignment`). Both methods
/// are deterministic ports of SciPy's and give its permutations.
pub fn quadratic_assignment(a: &Array2<f64>, b: &Array2<f64>, method: QapMethod, maximize: bool) -> Result<QapResult, ErrorsJSL> {
    let n = a.nrows();
    if a.dim() != (n, n) || b.dim() != (n, n) {
        return Err(ErrorsJSL::InvalidInputRange("A and B must be square and of the same size"));
    }
    if n == 0 {
        return Ok(QapResult { perm: Vec::new(), fun: 0.0, nit: 0 });
    }
    let sign = if maximize { -1.0 } else { 1.0 };
    match method {
        QapMethod::FaqWith(options) => quadratic_assignment_seeded(a, b, &options, maximize, None),
        QapMethod::Faq { maxiter, tol } => {
            let mut p = Array2::from_elem((n, n), 1.0 / n as f64);
            let mut nit = 0;
            for _ in 0..maxiter {
                nit += 1;
                let grad = a.dot(&p).dot(&b.t()) + a.t().dot(&p).dot(b);
                let (_, cols) = linear_sum_assignment(&grad, maximize)?;
                let q = Array2::from_shape_fn((n, n), |(i, j)| if cols[i] == j { 1.0 } else { 0.0 });
                let r = &p - &q;
                // f(P + t R) is quadratic in t: a t² + b t + const.
                let ar = a.t().dot(&r);
                let br = b.dot(&r.t());
                let b22a: f64 = (0..n).map(|i| (0..n).map(|j| ar[(i, j)] * b[(j, cols[i])]).sum::<f64>()).sum();
                let b22b: f64 = (0..n).map(|i| (0..n).map(|j| a[(i, j)] * br[(cols[i], j)]).sum::<f64>()).sum();
                let qa: f64 = (0..n).map(|i| (0..n).map(|j| ar[(j, i)] * br[(i, j)]).sum::<f64>()).sum();
                let qb = b22a + b22b;
                let alpha = if qa * sign > 0.0 && (0.0..=1.0).contains(&(-qb / (2.0 * qa))) {
                    -qb / (2.0 * qa)
                } else if 0.0 <= (qb + qa) * sign {
                    0.0
                } else {
                    1.0
                };
                let next = &p * alpha + &q * (1.0 - alpha);
                let change = (&p - &next).iter().map(|v| v * v).sum::<f64>().sqrt() / (n as f64).sqrt();
                p = next;
                if change < tol {
                    break;
                }
            }
            let (_, perm) = linear_sum_assignment(&p, true)?;
            Ok(QapResult { fun: qap_score(a, b, &perm), perm, nit })
        }
        QapMethod::TwoOpt { initial } => {
            let mut perm: Vec<usize> = if initial.is_empty() { (0..n).collect() } else { initial };
            let mut seen = perm.clone();
            seen.sort_unstable();
            if seen != (0..n).collect::<Vec<_>>() {
                return Err(ErrorsJSL::InvalidInputRange("the initial guess must be a permutation of 0..n"));
            }
            let mut best = qap_score(a, b, &perm);
            let mut nit = 0;
            'outer: loop {
                for i in 0..n {
                    for j in i..n {
                        nit += 1;
                        perm.swap(i, j);
                        let s = qap_score(a, b, &perm);
                        if s * sign < best * sign {
                            best = s;
                            continue 'outer;
                        }
                        perm.swap(i, j);
                    }
                }
                break;
            }
            Ok(QapResult { perm, fun: best, nit })
        }
    }
}
// ANCHOR_END: qap

/// Options of [`quadratic_assignment_seeded`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FaqOptions {
    /// The largest number of Frank-Wolfe iterations (SciPy's `maxiter`).
    pub maxiter: usize,
    /// The convergence tolerance on the change of the doubly stochastic matrix.
    pub tol: f64,
    /// Seeds: node `a` of `A` is matched to node `b` of `B` for each `(a, b)` (SciPy's
    /// `partial_match`). The other nodes are matched by the algorithm.
    pub partial_match: Vec<(usize, usize)>,
    /// Shuffle the order of the unmatched nodes of `B` before solving, to break ties between equally
    /// good assignments at random instead of by index (SciPy's `shuffle_input`). It has no effect
    /// when the gradients are not degenerate. It needs the uniform source passed as
    /// `randomized_start`.
    pub shuffle_input: bool,
}

impl Default for FaqOptions {
    fn default() -> Self {
        FaqOptions { maxiter: 30, tol: 0.03, partial_match: Vec::new(), shuffle_input: false }
    }
}

impl FaqOptions {
    /// The defaults with the given seeds `(node of A, node of B)`.
    pub fn with_partial_match(partial_match: Vec<(usize, usize)>) -> Self {
        FaqOptions { partial_match, ..Default::default() }
    }

    /// Turns on `shuffle_input`.
    pub fn with_shuffle_input(mut self) -> Self {
        self.shuffle_input = true;
        self
    }

    /// Sets the iteration limit and the tolerance.
    pub fn with_limits(mut self, maxiter: usize, tol: f64) -> Self {
        self.maxiter = maxiter;
        self.tol = tol;
        self
    }
}

/// Sinkhorn-Knopp scaling to a doubly stochastic matrix (SciPy's `_doubly_stochastic`).
fn doubly_stochastic(p: &Array2<f64>, tol: f64) -> Array2<f64> {
    let n = p.nrows();
    let mut c: Vec<f64> = (0..n).map(|j| 1.0 / p.column(j).sum()).collect();
    let mut r: Vec<f64> = (0..n).map(|i| 1.0 / (0..n).map(|j| p[(i, j)] * c[j]).sum::<f64>()).collect();
    let mut scaled = p.clone();
    for _ in 0..1000 {
        let rows_ok = (0..n).all(|i| (scaled.row(i).sum() - 1.0).abs() < tol);
        let cols_ok = (0..n).all(|j| (scaled.column(j).sum() - 1.0).abs() < tol);
        if rows_ok && cols_ok {
            break;
        }
        c = (0..n).map(|j| 1.0 / (0..n).map(|i| r[i] * p[(i, j)]).sum::<f64>()).collect();
        r = (0..n).map(|i| 1.0 / (0..n).map(|j| p[(i, j)] * c[j]).sum::<f64>()).collect();
        scaled = Array2::from_shape_fn((n, n), |(i, j)| r[i] * p[(i, j)] * c[j]);
    }
    scaled
}

// ANCHOR: qap_seeded
/// Fast Approximate QAP with seeds (SciPy's `quadratic_assignment` with `partial_match`, after
/// Fishkind et al.'s seeded graph matching): the matched nodes are moved to the front of both
/// matrices, which are split into seed and non-seed blocks, and Frank-Wolfe runs on the
/// non-seed block with the seeds contributing a constant term to the gradient and linear terms to
/// the step size. `randomized_start` replaces the barycentre by the mean of the barycentre and a
/// random doubly stochastic matrix, drawn from `uniform` (values in `[0, 1)`), so that restarts
/// from different random streams explore different local optima.
pub fn quadratic_assignment_seeded(a: &Array2<f64>, b: &Array2<f64>, options: &FaqOptions, maximize: bool, mut randomized_start: Option<&mut dyn FnMut() -> f64>) -> Result<QapResult, ErrorsJSL> {
    let n = a.nrows();
    if a.dim() != (n, n) || b.dim() != (n, n) {
        return Err(ErrorsJSL::InvalidInputRange("A and B must be square and of the same size"));
    }
    let seeds = &options.partial_match;
    let (mut used_a, mut used_b) = (vec![false; n], vec![false; n]);
    for &(i, j) in seeds {
        if i >= n || j >= n || used_a[i] || used_b[j] {
            return Err(ErrorsJSL::InvalidInputRange("partial_match entries must be distinct node indices below n"));
        }
        used_a[i] = true;
        used_b[j] = true;
    }
    let (ns, nu) = (seeds.len(), n - seeds.len());
    if n == 0 || nu == 0 {
        let mut perm = vec![0; n];
        for &(i, j) in seeds {
            perm[i] = j;
        }
        return Ok(QapResult { fun: qap_score(a, b, &perm), perm, nit: 0 });
    }
    let sign = if maximize { -1.0 } else { 1.0 };
    let perm_a: Vec<usize> = seeds.iter().map(|s| s.0).chain((0..n).filter(|&i| !used_a[i])).collect();
    let mut perm_b: Vec<usize> = seeds.iter().map(|s| s.1).chain((0..n).filter(|&j| !used_b[j])).collect();
    if options.shuffle_input {
        let u = randomized_start.as_deref_mut().ok_or(ErrorsJSL::InvalidInputRange("shuffle_input needs a uniform source (pass randomized_start)"))?;
        // Fisher-Yates on the unmatched nodes of B.
        for i in (ns + 1..n).rev() {
            let j = ns + (u() * (i - ns + 1) as f64) as usize;
            perm_b.swap(i, j.min(i));
        }
    }
    let pa = a.select(ndarray::Axis(0), &perm_a).select(ndarray::Axis(1), &perm_a);
    let pb = b.select(ndarray::Axis(0), &perm_b).select(ndarray::Axis(1), &perm_b);
    let block = |m: &Array2<f64>, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| m.slice(ndarray::s![rows, cols]).to_owned();
    let (a12, a21, a22) = (block(&pa, 0..ns, ns..n), block(&pa, ns..n, 0..ns), block(&pa, ns..n, ns..n));
    let (b12, b21, b22) = (block(&pb, 0..ns, ns..n), block(&pb, ns..n, 0..ns), block(&pb, ns..n, ns..n));
    let const_sum = a21.dot(&b21.t()) + a12.t().dot(&b12);
    let mut p = Array2::from_elem((nu, nu), 1.0 / nu as f64);
    if let Some(u) = randomized_start {
        let k = doubly_stochastic(&Array2::from_shape_fn((nu, nu), |_| u()), 1e-3);
        p = (&p + &k) * 0.5;
    }
    let mut nit = 0;
    for _ in 0..options.maxiter {
        nit += 1;
        let grad = &const_sum + &a22.dot(&p).dot(&b22.t()) + &a22.t().dot(&p).dot(&b22);
        let (_, cols) = linear_sum_assignment(&grad, maximize)?;
        let q = Array2::from_shape_fn((nu, nu), |(i, j)| if cols[i] == j { 1.0 } else { 0.0 });
        let r = &p - &q;
        let b21t = (r.t().dot(&a21) * &b21).sum();
        let b12t = (r.t().dot(&a12.t()) * b12.t()).sum();
        let ar22 = a22.t().dot(&r);
        let br22 = b22.dot(&r.t());
        let b22a: f64 = (0..nu).map(|i| (0..nu).map(|j| ar22[(i, j)] * b22[(j, cols[i])]).sum::<f64>()).sum();
        let b22b: f64 = (0..nu).map(|i| (0..nu).map(|j| a22[(i, j)] * br22[(cols[i], j)]).sum::<f64>()).sum();
        let qa: f64 = (0..nu).map(|i| (0..nu).map(|j| ar22[(j, i)] * br22[(i, j)]).sum::<f64>()).sum();
        let qb = b21t + b12t + b22a + b22b;
        let alpha = if qa * sign > 0.0 && (0.0..=1.0).contains(&(-qb / (2.0 * qa))) {
            -qb / (2.0 * qa)
        } else if 0.0 <= (qb + qa) * sign {
            0.0
        } else {
            1.0
        };
        let next = &p * alpha + &q * (1.0 - alpha);
        let change = (&p - &next).iter().map(|v| v * v).sum::<f64>().sqrt() / (nu as f64).sqrt();
        p = next;
        if change < options.tol {
            break;
        }
    }
    let (_, col) = linear_sum_assignment(&p, true)?;
    let mut perm = vec![0; n];
    for (k, &i) in perm_a.iter().enumerate() {
        perm[i] = if k < ns { perm_b[k] } else { perm_b[ns + col[k - ns]] };
    }
    Ok(QapResult { fun: qap_score(a, b, &perm), perm, nit })
}
// ANCHOR_END: qap_seeded

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_hidden_permutation() {
        // B is A relabelled by a permutation: the optimum of the maximisation is that
        // permutation, and 2-opt and FAQ both find it on this small, well-separated instance.
        let n = 8;
        let a = Array2::from_shape_fn((n, n), |(i, j)| if i == j { 0.0 } else { ((i * 7 + j * 3) % 11) as f64 + (i as f64 - j as f64).abs() });
        let hidden = [3usize, 0, 6, 1, 7, 2, 5, 4];
        let mut b = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                b[(hidden[i], hidden[j])] = a[(i, j)];
            }
        }
        let best = qap_score(&a, &b, &hidden);
        // SciPy: FAQ finds the hidden permutation in 2 iterations; 2-opt from the identity
        // (SciPy's partial_guess) finds it after trying 144 swaps.
        let f = quadratic_assignment(&a, &b, QapMethod::default(), true).unwrap();
        assert_eq!((f.perm.as_slice(), f.fun, f.nit), (&hidden[..], best, 2));
        let r = quadratic_assignment(&a, &b, QapMethod::TwoOpt { initial: Vec::new() }, true).unwrap();
        assert_eq!((r.perm, r.fun, r.nit), (hidden.to_vec(), best, 144));
        assert_eq!(qap_score(&a, &b, &f.perm), f.fun);
    }

    #[test]
    fn the_plain_function_takes_seeds_through_faq_with() {
        let n = 10;
        let a = Array2::from_shape_fn((n, n), |(i, j)| ((i * 5 + j * 11 + i * j) % 13) as f64);
        let b = Array2::from_shape_fn((n, n), |(i, j)| ((i * 3 + j * 7 + 2 * i * j) % 17) as f64);
        let opts = FaqOptions::with_partial_match(vec![(0, 5), (3, 1)]);
        let via_method = quadratic_assignment(&a, &b, QapMethod::FaqWith(opts.clone()), true).unwrap();
        let direct = quadratic_assignment_seeded(&a, &b, &opts, true, None).unwrap();
        assert_eq!((via_method.perm.clone(), via_method.nit), (direct.perm, direct.nit));
        assert!(via_method.perm[0] == 5 && via_method.perm[3] == 1);
        // Without seeds it is the default method.
        let plain = quadratic_assignment(&a, &b, QapMethod::default(), false).unwrap();
        assert_eq!(quadratic_assignment(&a, &b, QapMethod::FaqWith(FaqOptions::default()), false).unwrap().perm, plain.perm);
        // Shuffling needs the random source.
        assert!(quadratic_assignment(&a, &b, QapMethod::FaqWith(FaqOptions::default().with_shuffle_input()), false).is_err());
    }

    #[test]
    fn seeded_faq_keeps_the_seeds_and_reduces_to_the_unseeded_one() {
        let n = 10;
        let a = Array2::from_shape_fn((n, n), |(i, j)| ((i * 5 + j * 11 + i * j) % 13) as f64);
        let b = Array2::from_shape_fn((n, n), |(i, j)| ((i * 3 + j * 7 + 2 * i * j) % 17) as f64);
        // No seeds: the same as the plain method.
        let plain = quadratic_assignment(&a, &b, QapMethod::default(), false).unwrap();
        let none = quadratic_assignment_seeded(&a, &b, &FaqOptions::default(), false, None).unwrap();
        assert_eq!((none.perm.clone(), none.nit), (plain.perm.clone(), plain.nit));
        // Seeds are kept, the result is a permutation, and the full seed set returns the seeds.
        let opts = FaqOptions { partial_match: vec![(0, 5), (3, 1), (7, 7)], ..Default::default() };
        let r = quadratic_assignment_seeded(&a, &b, &opts, true, None).unwrap();
        assert!(r.perm[0] == 5 && r.perm[3] == 1 && r.perm[7] == 7);
        let mut sorted = r.perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        let full = FaqOptions { partial_match: (0..n).map(|i| (i, (i + 1) % n)).collect(), ..Default::default() };
        assert_eq!(quadratic_assignment_seeded(&a, &b, &full, false, None).unwrap().perm, (0..n).map(|i| (i + 1) % n).collect::<Vec<_>>());
        // A randomised start gives a valid permutation, and invalid seeds are refused.
        let mut state = 9u64;
        let mut u = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let rr = quadratic_assignment_seeded(&a, &b, &FaqOptions::default(), false, Some(&mut u)).unwrap();
        assert_eq!(rr.perm.len(), n);
        assert!(quadratic_assignment_seeded(&a, &b, &FaqOptions { partial_match: vec![(0, 1), (0, 2)], ..Default::default() }, false, None).is_err());
        // shuffle_input needs the uniform source, keeps the seeds, and returns a permutation.
        assert!(quadratic_assignment_seeded(&a, &b, &FaqOptions::default().with_shuffle_input(), false, None).is_err());
        let opts = FaqOptions { partial_match: vec![(0, 5), (3, 1)], shuffle_input: true, ..Default::default() };
        let rs = quadratic_assignment_seeded(&a, &b, &opts, true, Some(&mut u)).unwrap();
        assert!(rs.perm[0] == 5 && rs.perm[3] == 1);
        let mut sorted = rs.perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    }
}
