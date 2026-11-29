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

    /// Solves `L Lᵀ x = b` by forward and back substitution.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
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
    Ok(IncompleteCholesky { n, rows, diag, shift })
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
