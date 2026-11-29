//! Incomplete Cholesky factorisations `A ≈ L Lᵀ` of symmetric positive definite matrices as
//! preconditioners for conjugate gradients: IC(0), which keeps the sparsity pattern of the lower
//! triangle of `A`, and a threshold version (ICT) that drops small entries and caps the fill per
//! row. SciPy has no incomplete Cholesky; the algorithms are those of PETSc and scikit-sparse.

use super::formats::CsrMatrix;
use super::iterative::LinearOperator;
use crate::error::{LinalgError, Result};
use std::collections::BTreeMap;

/// An incomplete Cholesky factorisation `A + α diag(A) ≈ L Lᵀ`, with `L` lower triangular.
#[derive(Clone, Debug)]
pub struct IncompleteCholesky {
    n: usize,
    /// Row `i` of `L` left of the diagonal: `(column, value)`, by increasing column.
    rows: Vec<Vec<(usize, f64)>>,
    /// The diagonal of `L`.
    diag: Vec<f64>,
    shift: f64,
    /// The ordering the matrix was permuted by before factoring: `order[k]` is the original index
    /// at position `k`.
    order: Option<Vec<usize>>,
}

/// The ordering applied before an incomplete factorisation: the factor of `P A Pᵀ` is a different
/// (and often better) preconditioner than that of `A`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IcOrdering {
    /// The matrix as given.
    Natural,
    /// Reverse Cuthill-McKee: a small bandwidth.
    ReverseCuthillMcKee,
    /// Minimum degree (approximate): little fill, which makes IC(k) and ICT keep more of what
    /// matters.
    MinimumDegree,
}

#[derive(Clone, Copy)]
enum Mode {
    /// Updates outside the pattern of `A` are discarded.
    Pattern,
    /// Entries below `tau ‖aᵢ‖₂` are dropped, and each row keeps its `max_fill` largest.
    Threshold { drop_tol: f64, max_fill: usize },
}

impl IncompleteCholesky {
    // ANCHOR: ic0
    /// IC(0): the factor has exactly the sparsity pattern of the lower triangle of `A`. If a pivot
    /// turns out non-positive, which can happen even for an SPD matrix, the factorisation is
    /// restarted with the diagonal increased to `(1 + α) diag(A)` for a growing `α` (Manteuffel's
    /// shift); the shift used is reported by [`IncompleteCholesky::shift`].
    pub fn ic0(a: &CsrMatrix) -> Result<IncompleteCholesky> {
        Self::with_shifts(a, Mode::Pattern)
    }
    // ANCHOR_END: ic0

    /// IC(0) with a given shift `α ≥ 0` and no retry: fails with
    /// [`LinalgError::NotPositiveDefinite`] if a pivot is not positive.
    pub fn ic0_shifted(a: &CsrMatrix, shift: f64) -> Result<IncompleteCholesky> {
        factor(a, Mode::Pattern, shift)
    }

    // ANCHOR: icholk
    /// IC(k): the factor keeps the entries whose *level of fill* is at most `level`. Entries of `A`
    /// have level 0, and an entry created by eliminating column `j` from entries of levels `a` and
    /// `b` has level `a + b + 1`; IC(0) is [`IncompleteCholesky::ic0`], and a large `level` gives the
    /// exact factor. With `modified`, every update that is dropped is subtracted from the two
    /// diagonal entries it would have changed (MIC, Gustafsson 1978), so that `L Lᵀ` has the row
    /// sums of `A` (up to the shift): this improves the condition number of the preconditioned
    /// system of a Laplacian-like matrix from `O(h⁻²)` to `O(h⁻¹)`. The elimination is
    /// right-looking, because the compensation changes diagonals that are not yet used.
    /// A failing pivot restarts with a shift, as for [`IncompleteCholesky::ic0`].
    pub fn ic_k(a: &CsrMatrix, level: usize, modified: bool) -> Result<IncompleteCholesky> {
        let pattern = level_pattern(a, level)?;
        let mut shift = 0.0;
        loop {
            match factor_right_looking(a, &pattern, modified, shift) {
                Err(LinalgError::NotPositiveDefinite(_)) if shift < 1e3 => shift = if shift == 0.0 { 1e-3 } else { shift * 2.0 },
                other => return other,
            }
        }
    }
    // ANCHOR_END: icholk

    /// The threshold version, ICT(τ, p): fill is allowed, but every entry of row `i` smaller than
    /// `τ ‖aᵢ‖₂` is dropped, and only the `p` largest entries of each row are kept (the diagonal
    /// always). With `τ = 0` and a large `p` it is the exact Cholesky factor.
    pub fn ict(a: &CsrMatrix, drop_tol: f64, max_fill: usize) -> Result<IncompleteCholesky> {
        Self::with_shifts(a, Mode::Threshold { drop_tol, max_fill })
    }

    fn with_shifts(a: &CsrMatrix, mode: Mode) -> Result<IncompleteCholesky> {
        let mut shift = 0.0;
        loop {
            match factor(a, mode, shift) {
                Err(LinalgError::NotPositiveDefinite(_)) if shift < 1e3 => shift = if shift == 0.0 { 1e-3 } else { shift * 2.0 },
                other => return other,
            }
        }
    }

    // ANCHOR: ic_ordered
    /// The factorisation of `P A Pᵀ` for the ordering `P` chosen by `ordering`, with `factor` (for
    /// example `|m| IncompleteCholesky::ic_k(m, 1, false)`); [`IncompleteCholesky::solve`] applies
    /// the permutation, so the result is used exactly like an unordered factor. Ordering helps
    /// ICT and IC(k) most; IC(0) keeps the pattern of `A`, which an ordering changes.
    pub fn ordered(a: &CsrMatrix, ordering: IcOrdering, factor: impl FnOnce(&CsrMatrix) -> Result<IncompleteCholesky>) -> Result<IncompleteCholesky> {
        let order = match ordering {
            IcOrdering::Natural => return factor(a),
            IcOrdering::ReverseCuthillMcKee => super::direct::reverse_cuthill_mckee(a),
            IcOrdering::MinimumDegree => super::amd::minimum_degree(a),
        };
        let n = a.nrows;
        if a.ncols != n || order.len() != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let mut position = vec![0usize; n];
        for (k, &o) in order.iter().enumerate() {
            position[o] = k;
        }
        let (mut rows, mut cols, mut vals) = (Vec::with_capacity(a.nnz()), Vec::with_capacity(a.nnz()), Vec::with_capacity(a.nnz()));
        for i in 0..n {
            for p in a.indptr[i]..a.indptr[i + 1] {
                rows.push(position[i]);
                cols.push(position[a.indices[p]]);
                vals.push(a.data[p]);
            }
        }
        let permuted = CsrMatrix::from_triplets(n, n, &rows, &cols, &vals)?;
        let mut ic = factor(&permuted)?;
        ic.order = Some(order);
        Ok(ic)
    }
    // ANCHOR_END: ic_ordered

    /// Solves `L Lᵀ x = b` by forward and back substitution (with the permutation, if the factor was
    /// made by [`IncompleteCholesky::ordered`]).
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        match &self.order {
            None => self.solve_natural(b),
            Some(order) => {
                let permuted: Vec<f64> = order.iter().map(|&o| b[o]).collect();
                let z = self.solve_natural(&permuted);
                let mut x = vec![0.0; b.len()];
                for (k, &o) in order.iter().enumerate() {
                    x[o] = z[k];
                }
                x
            }
        }
    }

    fn solve_natural(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for i in 0..self.n {
            let s: f64 = self.rows[i].iter().map(|&(j, v)| v * x[j]).sum();
            x[i] = (x[i] - s) / self.diag[i];
        }
        for i in (0..self.n).rev() {
            x[i] /= self.diag[i];
            let xi = x[i];
            for &(j, v) in &self.rows[i] {
                x[j] -= v * xi;
            }
        }
        x
    }

    /// The stored entries of `L`, diagonal included.
    pub fn nnz(&self) -> usize {
        self.n + self.rows.iter().map(Vec::len).sum::<usize>()
    }

    /// The diagonal shift `α` of the factorised matrix `A + α diag(A)`.
    pub fn shift(&self) -> f64 {
        self.shift
    }
}

/// The strictly lower pattern of IC(k): `pattern[j]` lists the rows `i > j` of column `j`.
fn level_pattern(a: &CsrMatrix, level: usize) -> Result<Vec<Vec<usize>>> {
    let n = a.nrows;
    if a.ncols != n {
        return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
    }
    // Column j of the finished rows: row -> level. Row i meets column j through its entry (i, j):
    // eliminating j combines it with every (m, j), j < m < i, into a possible entry (i, m).
    let mut cols_lev: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); n];
    for i in 0..n {
        let mut r: BTreeMap<usize, usize> = (a.indptr[i]..a.indptr[i + 1]).map(|p| a.indices[p]).filter(|&j| j < i).map(|j| (j, 0)).collect();
        let mut next = 0;
        while let Some((&j, &lij)) = r.range(next..i).next() {
            next = j + 1;
            for (&m, &lmj) in &cols_lev[j] {
                let lev = lij + lmj + 1;
                if lev <= level {
                    let e = r.entry(m).or_insert(lev);
                    *e = (*e).min(lev);
                }
            }
        }
        for (&j, &lev) in &r {
            cols_lev[j].insert(i, lev);
        }
    }
    let cols: Vec<Vec<usize>> = cols_lev.into_iter().map(|c| c.into_keys().collect()).collect();
    Ok(cols)
}

/// Right-looking IC on a given pattern, with optional diagonal compensation of the dropped updates.
fn factor_right_looking(a: &CsrMatrix, pattern: &[Vec<usize>], modified: bool, shift: f64) -> Result<IncompleteCholesky> {
    let n = a.nrows;
    let mut diag = vec![0.0; n];
    let mut cols: Vec<BTreeMap<usize, f64>> = pattern.iter().map(|rows| rows.iter().map(|&i| (i, 0.0)).collect()).collect();
    for i in 0..n {
        for p in a.indptr[i]..a.indptr[i + 1] {
            let (j, v) = (a.indices[p], a.data[p]);
            if j == i {
                diag[i] += v;
            } else if j < i {
                *cols[j].get_mut(&i).expect("the pattern contains the pattern of A") += v;
            }
        }
        diag[i] *= 1.0 + shift;
    }
    let mut factored: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    let mut l_diag = vec![0.0; n];
    for k in 0..n {
        let d = diag[k];
        if d <= 0.0 || !d.is_finite() {
            return Err(LinalgError::NotPositiveDefinite(k));
        }
        let dk = d.sqrt();
        l_diag[k] = dk;
        let col: Vec<(usize, f64)> = std::mem::take(&mut cols[k]).into_iter().map(|(i, v)| (i, v / dk)).collect();
        for (x, &(i, lik)) in col.iter().enumerate() {
            diag[i] -= lik * lik;
            for &(j, ljk) in &col[..x] {
                // The update of entry (i, j), i > j, of the trailing matrix.
                let upd = lik * ljk;
                match cols[j].get_mut(&i) {
                    Some(v) => *v -= upd,
                    None if modified => {
                        diag[i] -= upd;
                        diag[j] -= upd;
                    }
                    None => {}
                }
            }
        }
        factored.push(col);
    }
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (j, col) in factored.iter().enumerate() {
        for &(i, v) in col {
            rows[i].push((j, v));
        }
    }
    Ok(IncompleteCholesky { n, rows, diag: l_diag, shift, order: None })
}

// ANCHOR: ic_factor
/// The up-looking factorisation: row `i` of `L` solves `L₀ ℓᵢ = aᵢ` against the rows computed so
/// far. Working left to right, each entry `ℓᵢⱼ = wⱼ / ℓⱼⱼ` is final once the contributions of the
/// earlier entries have been subtracted, and then updates the entries to its right through column
/// `j` of `L`.
fn factor(a: &CsrMatrix, mode: Mode, shift: f64) -> Result<IncompleteCholesky> {
    let n = a.nrows;
    if a.ncols != n {
        return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
    }
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    let mut diag: Vec<f64> = Vec::with_capacity(n);
    // Column j of L below the diagonal, for the rows finished so far: (row, value).
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        let mut w: BTreeMap<usize, f64> = BTreeMap::new();
        let mut aii = 0.0;
        let mut norm = 0.0;
        for p in a.indptr[i]..a.indptr[i + 1] {
            let (j, v) = (a.indices[p], a.data[p]);
            norm += v * v;
            if j < i {
                *w.entry(j).or_insert(0.0) += v;
            } else if j == i {
                aii += v;
            }
        }
        let (tau, max_fill) = match mode {
            Mode::Pattern => (0.0, usize::MAX),
            Mode::Threshold { drop_tol, max_fill } => (drop_tol * norm.sqrt(), max_fill),
        };
        let mut sum_sq = 0.0;
        let mut kept: Vec<(usize, f64)> = Vec::new();
        let mut next = 0;
        while let Some((&j, &wj)) = w.range(next..i).next() {
            next = j + 1;
            let lij = wj / diag[j];
            if matches!(mode, Mode::Threshold { .. }) && lij.abs() < tau {
                w.remove(&j);
                continue;
            }
            w.insert(j, lij);
            for &(m, lmj) in &cols[j] {
                match mode {
                    Mode::Pattern => {
                        if let Some(x) = w.get_mut(&m) {
                            *x -= lij * lmj;
                        }
                    }
                    Mode::Threshold { .. } => *w.entry(m).or_insert(0.0) -= lij * lmj,
                }
            }
        }
        let mut entries: Vec<(usize, f64)> = w.into_iter().filter(|&(_, v)| v != 0.0).collect();
        if entries.len() > max_fill {
            entries.sort_by(|x, y| y.1.abs().total_cmp(&x.1.abs()));
            entries.truncate(max_fill);
            entries.sort_by_key(|e| e.0);
        }
        for &(j, v) in &entries {
            sum_sq += v * v;
            kept.push((j, v));
        }
        let d = aii * (1.0 + shift) - sum_sq;
        if d <= 1e-14 * aii.abs() || d <= 0.0 || !d.is_finite() {
            return Err(LinalgError::NotPositiveDefinite(i));
        }
        let dii = d.sqrt();
        for &(j, v) in &kept {
            cols[j].push((i, v));
        }
        rows.push(kept);
        diag.push(dii);
    }
    Ok(IncompleteCholesky { n, rows, diag, shift, order: None })
}
// ANCHOR_END: ic_factor

/// As a preconditioner, `M = (L Lᵀ)⁻¹`.
impl LinearOperator for IncompleteCholesky {
    fn shape(&self) -> (usize, usize) {
        (self.n, self.n)
    }
    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        self.solve(x)
    }
    fn rmatvec(&self, x: &[f64]) -> Vec<f64> {
        self.solve(x)
    }
}
