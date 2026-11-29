//! Complex sparse matrices (`scipy.sparse` with `complex128` data): COO and CSR storage with
//! products, adjoints and conversions; a sparse LU factorisation with partial pivoting and the
//! fill-reducing orderings of the real code; and the Krylov solvers CG (Hermitian positive
//! definite), GMRES and BiCGSTAB for any [`ComplexLinearOperator`].
//!
//! See the book entry [Sparse matrices and iterative solvers](https://jwkunz.github.io/lib_jsl/book/linear_algebra/sparse.html).

use super::direct::{Ordering, reverse_cuthill_mckee};
use super::formats::CsrMatrix;
use super::{colamd, minimum_degree};
use crate::error::{LinalgError, Result};
use ndarray::Array2;
use num_complex::Complex;

type C = Complex<f64>;

/// A complex sparse matrix in coordinate form: duplicate entries are summed on conversion.
#[derive(Clone, Debug, Default)]
pub struct ComplexCooMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    pub values: Vec<C>,
}

impl ComplexCooMatrix {
    pub fn new(nrows: usize, ncols: usize) -> Self {
        ComplexCooMatrix { nrows, ncols, rows: Vec::new(), cols: Vec::new(), values: Vec::new() }
    }

    /// Adds an entry (`value` is added to any existing entry at `(row, col)` on conversion).
    pub fn push(&mut self, row: usize, col: usize, value: C) {
        self.rows.push(row);
        self.cols.push(col);
        self.values.push(value);
    }

    pub fn to_csr(&self) -> Result<ComplexCsrMatrix> {
        ComplexCsrMatrix::from_triplets(self.nrows, self.ncols, &self.rows, &self.cols, &self.values)
    }
}

/// A complex sparse matrix in compressed sparse row form, with the column indices of each row
/// increasing.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexCsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<C>,
}

impl ComplexCsrMatrix {
    /// Builds a matrix from triplets, summing duplicates (SciPy's `coo_array(...).tocsr()`).
    pub fn from_triplets(nrows: usize, ncols: usize, rows: &[usize], cols: &[usize], values: &[C]) -> Result<Self> {
        if rows.len() != cols.len() || rows.len() != values.len() {
            return Err(LinalgError::Shape("triplet arrays of different lengths".into()));
        }
        if rows.iter().any(|&r| r >= nrows) || cols.iter().any(|&c| c >= ncols) {
            return Err(LinalgError::Shape("a triplet lies outside the matrix".into()));
        }
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&k| (rows[k], cols[k]));
        let (mut indptr, mut indices, mut data) = (vec![0usize; nrows + 1], Vec::new(), Vec::new());
        let mut last: Option<(usize, usize)> = None;
        for &k in &order {
            if last == Some((rows[k], cols[k])) {
                *data.last_mut().expect("an entry") += values[k];
            } else {
                indices.push(cols[k]);
                data.push(values[k]);
                indptr[rows[k] + 1] += 1;
                last = Some((rows[k], cols[k]));
            }
        }
        for i in 0..nrows {
            indptr[i + 1] += indptr[i];
        }
        Ok(ComplexCsrMatrix { nrows, ncols, indptr, indices, data })
    }

    /// The matrix `real + i·imag` of two real sparse matrices of the same shape.
    pub fn from_real_imag(real: &CsrMatrix, imag: &CsrMatrix) -> Result<Self> {
        if (real.nrows, real.ncols) != (imag.nrows, imag.ncols) {
            return Err(LinalgError::Shape("real and imaginary parts of different shapes".into()));
        }
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (m, im) in [(real, 0.0), (imag, 1.0)] {
            for i in 0..m.nrows {
                for p in m.indptr[i]..m.indptr[i + 1] {
                    r.push(i);
                    c.push(m.indices[p]);
                    v.push(if im == 0.0 { C::new(m.data[p], 0.0) } else { C::new(0.0, m.data[p]) });
                }
            }
        }
        Self::from_triplets(real.nrows, real.ncols, &r, &c, &v)
    }

    /// From a dense matrix, keeping the entries of modulus above `tol`.
    pub fn from_dense(a: &Array2<C>, tol: f64) -> Self {
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for ((i, j), &x) in a.indexed_iter() {
            if x.norm() > tol {
                r.push(i);
                c.push(j);
                v.push(x);
            }
        }
        Self::from_triplets(a.nrows(), a.ncols(), &r, &c, &v).expect("indices in range")
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn to_dense(&self) -> Array2<C> {
        let mut d = Array2::from_elem((self.nrows, self.ncols), C::new(0.0, 0.0));
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                d[(i, self.indices[p])] += self.data[p];
            }
        }
        d
    }

    /// `A x`.
    pub fn matvec(&self, x: &[C]) -> Vec<C> {
        (0..self.nrows).map(|i| (self.indptr[i]..self.indptr[i + 1]).map(|p| self.data[p] * x[self.indices[p]]).sum()).collect()
    }

    /// `Aᴴ x`.
    pub fn rmatvec(&self, x: &[C]) -> Vec<C> {
        let mut out = vec![C::new(0.0, 0.0); self.ncols];
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                out[self.indices[p]] += self.data[p].conj() * x[i];
            }
        }
        out
    }

    fn transposed(&self, conjugate: bool) -> ComplexCsrMatrix {
        let (mut r, mut c, mut v) = (Vec::with_capacity(self.nnz()), Vec::with_capacity(self.nnz()), Vec::with_capacity(self.nnz()));
        for i in 0..self.nrows {
            for p in self.indptr[i]..self.indptr[i + 1] {
                r.push(self.indices[p]);
                c.push(i);
                v.push(if conjugate { self.data[p].conj() } else { self.data[p] });
            }
        }
        Self::from_triplets(self.ncols, self.nrows, &r, &c, &v).expect("indices in range")
    }

    /// The transpose `Aᵀ`.
    pub fn transpose(&self) -> ComplexCsrMatrix {
        self.transposed(false)
    }

    /// The conjugate transpose `Aᴴ`.
    pub fn adjoint(&self) -> ComplexCsrMatrix {
        self.transposed(true)
    }

    /// The complex conjugate `Ā`.
    pub fn conj(&self) -> ComplexCsrMatrix {
        ComplexCsrMatrix { data: self.data.iter().map(|v| v.conj()).collect(), ..self.clone() }
    }

    /// The diagonal.
    pub fn diagonal(&self) -> Vec<C> {
        (0..self.nrows.min(self.ncols))
            .map(|i| (self.indptr[i]..self.indptr[i + 1]).find(|&p| self.indices[p] == i).map_or(C::new(0.0, 0.0), |p| self.data[p]))
            .collect()
    }

    /// `α A + β B` for matrices of the same shape.
    pub fn add(&self, alpha: C, other: &ComplexCsrMatrix, beta: C) -> Result<ComplexCsrMatrix> {
        if (self.nrows, self.ncols) != (other.nrows, other.ncols) {
            return Err(LinalgError::Shape("matrices of different shapes".into()));
        }
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (m, w) in [(self, alpha), (other, beta)] {
            for i in 0..m.nrows {
                for p in m.indptr[i]..m.indptr[i + 1] {
                    r.push(i);
                    c.push(m.indices[p]);
                    v.push(w * m.data[p]);
                }
            }
        }
        Self::from_triplets(self.nrows, self.ncols, &r, &c, &v)
    }

    /// The product `A B`.
    pub fn matmul(&self, b: &ComplexCsrMatrix) -> Result<ComplexCsrMatrix> {
        if self.ncols != b.nrows {
            return Err(LinalgError::Shape(format!("{} × {} times {} × {}", self.nrows, self.ncols, b.nrows, b.ncols)));
        }
        let (mut indptr, mut indices, mut data) = (vec![0usize], Vec::new(), Vec::new());
        let mut acc = vec![C::new(0.0, 0.0); b.ncols];
        let mut mark = vec![usize::MAX; b.ncols];
        for i in 0..self.nrows {
            let mut cols: Vec<usize> = Vec::new();
            for p in self.indptr[i]..self.indptr[i + 1] {
                let (k, a) = (self.indices[p], self.data[p]);
                for q in b.indptr[k]..b.indptr[k + 1] {
                    let j = b.indices[q];
                    if mark[j] != i {
                        mark[j] = i;
                        acc[j] = C::new(0.0, 0.0);
                        cols.push(j);
                    }
                    acc[j] += a * b.data[q];
                }
            }
            cols.sort_unstable();
            for j in cols {
                indices.push(j);
                data.push(acc[j]);
            }
            indptr.push(indices.len());
        }
        Ok(ComplexCsrMatrix { nrows: self.nrows, ncols: b.ncols, indptr, indices, data })
    }

    /// The pattern as a real matrix of ones, for the orderings.
    fn pattern(&self) -> CsrMatrix {
        CsrMatrix { nrows: self.nrows, ncols: self.ncols, indptr: self.indptr.clone(), indices: self.indices.clone(), data: vec![1.0; self.nnz()] }
    }
}

// ANCHOR: complex_lu
/// A sparse LU factorisation `P A Q = L U` of a complex matrix: Gilbert and Peierls' left-looking
/// algorithm with partial pivoting by modulus, as [`SparseLu`](super::SparseLu), with the column
/// order `Q` from the pattern of `A`.
#[derive(Clone, Debug)]
pub struct ComplexSparseLu {
    n: usize,
    l: Vec<Vec<(usize, C)>>,
    u: Vec<Vec<(usize, C)>>,
    pivot_row: Vec<usize>,
    q: Vec<usize>,
}

impl ComplexSparseLu {
    /// Factorises with one of the real code's column orderings (applied to the pattern of `A`).
    pub fn factor(a: &ComplexCsrMatrix, ordering: Ordering) -> Result<ComplexSparseLu> {
        let n = a.nrows;
        if a.ncols != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let q = match ordering {
            Ordering::Natural => (0..n).collect(),
            Ordering::ReverseCuthillMcKee => reverse_cuthill_mckee(&a.pattern()),
            Ordering::MinimumDegree => minimum_degree(&a.pattern()),
        };
        Self::factor_with_order(a, &q)
    }

    /// Factorises with an explicit column order (for example the output of `colamd`).
    pub fn factor_with_order(a: &ComplexCsrMatrix, q: &[usize]) -> Result<ComplexSparseLu> {
        let n = a.nrows;
        if a.ncols != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let mut seen = vec![false; n];
        if q.len() != n || q.iter().any(|&c| c >= n || std::mem::replace(&mut seen[c], true)) {
            return Err(LinalgError::Shape(format!("the column order must be a permutation of 0..{n}")));
        }
        // Compressed columns.
        let t = a.transpose();
        let scale = a.data.iter().fold(0.0f64, |m, v| m.max(v.norm())).max(f64::MIN_POSITIVE);
        let mut l: Vec<Vec<(usize, C)>> = Vec::with_capacity(n);
        let mut u: Vec<Vec<(usize, C)>> = Vec::with_capacity(n);
        let mut pinv: Vec<Option<usize>> = vec![None; n];
        let mut pivot_row = Vec::with_capacity(n);
        let mut x = vec![C::new(0.0, 0.0); n];
        let mut mark = vec![usize::MAX; n];
        for (k, &col) in q.iter().enumerate() {
            // Column `col` of A is row `col` of Aᵀ.
            let (lo, hi) = (t.indptr[col], t.indptr[col + 1]);
            let mut topo: Vec<usize> = Vec::new();
            let mut stack: Vec<(usize, usize)> = Vec::new();
            for p in lo..hi {
                let r = t.indices[p];
                if mark[r] == k {
                    continue;
                }
                mark[r] = k;
                stack.push((r, 0));
                while let Some((v, child)) = stack.pop() {
                    let children = pinv[v].map(|j| &l[j][1..]);
                    match children.and_then(|c| c.get(child)) {
                        Some(&(w, _)) => {
                            stack.push((v, child + 1));
                            if mark[w] != k {
                                mark[w] = k;
                                stack.push((w, 0));
                            }
                        }
                        None => topo.push(v),
                    }
                }
            }
            for p in lo..hi {
                x[t.indices[p]] = t.data[p];
            }
            for &r in topo.iter().rev() {
                if let Some(j) = pinv[r] {
                    let ujk = x[r];
                    for &(i, lij) in &l[j][1..] {
                        x[i] -= lij * ujk;
                    }
                }
            }
            let mut ucol = Vec::new();
            let mut best: Option<(usize, C)> = None;
            for &r in &topo {
                match pinv[r] {
                    Some(j) => {
                        if x[r] != C::new(0.0, 0.0) {
                            ucol.push((j, x[r]));
                        }
                    }
                    None => {
                        if best.is_none_or(|(_, v)| x[r].norm() > v.norm()) {
                            best = Some((r, x[r]));
                        }
                    }
                }
            }
            let Some((piv, d)) = best.filter(|(_, v)| v.norm() > f64::EPSILON * scale * 1e-3) else {
                return Err(LinalgError::Singular(k));
            };
            ucol.sort_by_key(|e| e.0);
            ucol.push((k, d));
            let mut lcol = vec![(piv, C::new(1.0, 0.0))];
            for &r in &topo {
                if pinv[r].is_none() && r != piv && x[r] != C::new(0.0, 0.0) {
                    lcol.push((r, x[r] / d));
                }
            }
            for &r in &topo {
                x[r] = C::new(0.0, 0.0);
            }
            pinv[piv] = Some(k);
            pivot_row.push(piv);
            l.push(lcol);
            u.push(ucol);
        }
        Ok(ComplexSparseLu { n, l, u, pivot_row, q: q.to_vec() })
    }

    /// Solves `A x = b`.
    pub fn solve(&self, b: &[C]) -> Result<Vec<C>> {
        if b.len() != self.n {
            return Err(LinalgError::Shape(format!("right-hand side of length {}, expected {}", b.len(), self.n)));
        }
        let mut w = b.to_vec();
        let mut y = vec![C::new(0.0, 0.0); self.n];
        for j in 0..self.n {
            let yj = w[self.pivot_row[j]];
            y[j] = yj;
            for &(i, lij) in &self.l[j][1..] {
                w[i] -= lij * yj;
            }
        }
        for j in (0..self.n).rev() {
            let (_, ujj) = *self.u[j].last().expect("diagonal");
            let zj = y[j] / ujj;
            y[j] = zj;
            for &(i, uij) in &self.u[j][..self.u[j].len() - 1] {
                y[i] -= uij * zj;
            }
        }
        let mut x = vec![C::new(0.0, 0.0); self.n];
        for (k, &col) in self.q.iter().enumerate() {
            x[col] = y[k];
        }
        Ok(x)
    }

    /// The number of stored entries of `L` and `U` together.
    pub fn nnz(&self) -> usize {
        self.l.iter().map(|c| c.len()).sum::<usize>() + self.u.iter().map(|c| c.len()).sum::<usize>()
    }
}

/// Solves the complex sparse system `A x = b` (SciPy's `spsolve`) by a sparse LU factorisation
/// with the minimum-degree column ordering.
pub fn spsolve_complex(a: &ComplexCsrMatrix, b: &[C]) -> Result<Vec<C>> {
    ComplexSparseLu::factor(a, Ordering::MinimumDegree)?.solve(b)
}

/// A complex sparse LU factorisation with the COLAMD column ordering, which does not assume a
/// symmetric pattern.
pub fn spsolve_complex_colamd(a: &ComplexCsrMatrix, b: &[C]) -> Result<Vec<C>> {
    ComplexSparseLu::factor_with_order(a, &colamd(&a.pattern()))?.solve(b)
}
// ANCHOR_END: complex_lu

/// A complex linear operator `x ↦ A x`, for the complex Krylov solvers and as a preconditioner.
pub trait ComplexLinearOperator {
    /// `(rows, columns)`.
    fn shape(&self) -> (usize, usize);
    /// `A x`.
    fn matvec(&self, x: &[C]) -> Vec<C>;
}

impl ComplexLinearOperator for ComplexCsrMatrix {
    fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }
    fn matvec(&self, x: &[C]) -> Vec<C> {
        ComplexCsrMatrix::matvec(self, x)
    }
}

/// The preconditioner `M = diag(A)⁻¹`.
pub struct ComplexJacobi {
    inverse_diagonal: Vec<C>,
}

impl ComplexJacobi {
    pub fn new(a: &ComplexCsrMatrix) -> Result<Self> {
        let d = a.diagonal();
        if d.iter().any(|v| v.norm() == 0.0) {
            return Err(LinalgError::Singular(d.iter().position(|v| v.norm() == 0.0).unwrap_or(0)));
        }
        Ok(ComplexJacobi { inverse_diagonal: d.iter().map(|v| C::new(1.0, 0.0) / v).collect() })
    }
}

impl ComplexLinearOperator for ComplexJacobi {
    fn shape(&self) -> (usize, usize) {
        (self.inverse_diagonal.len(), self.inverse_diagonal.len())
    }
    fn matvec(&self, x: &[C]) -> Vec<C> {
        self.inverse_diagonal.iter().zip(x).map(|(d, v)| d * v).collect()
    }
}

/// The result of a complex iterative solve.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ComplexIterativeResult {
    pub x: Vec<C>,
    /// Matrix-vector products with `A` (GMRES counts inner iterations).
    pub iterations: usize,
    pub converged: bool,
    /// The residual norm after each iteration, starting with the initial one.
    pub residual_history: Vec<f64>,
}

/// Options of the complex solvers, as the real ones: convergence when `‖b − A x‖ ≤ max(rtol ‖b‖, atol)`.
pub use super::iterative::IterativeOptions as ComplexIterativeOptions;

fn dotc(a: &[C], b: &[C]) -> C {
    a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
}

fn norm2(a: &[C]) -> f64 {
    a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

fn axpy(y: &mut [C], a: C, x: &[C]) {
    y.iter_mut().zip(x).for_each(|(yi, xi)| *yi += a * xi);
}

fn residual(a: &dyn ComplexLinearOperator, b: &[C], x: &[C]) -> Vec<C> {
    a.matvec(x).iter().zip(b).map(|(p, q)| q - p).collect()
}

fn check(a: &dyn ComplexLinearOperator, b: &[C], x0: Option<&[C]>) -> Result<Vec<C>> {
    let (m, n) = a.shape();
    if m != n || b.len() != n {
        return Err(LinalgError::Shape(format!("operator {m} × {n} with right-hand side of length {}", b.len())));
    }
    Ok(x0.map_or(vec![C::new(0.0, 0.0); n], |v| v.to_vec()))
}

fn apply(m: Option<&dyn ComplexLinearOperator>, r: &[C]) -> Vec<C> {
    m.map_or_else(|| r.to_vec(), |m| m.matvec(r))
}

// ANCHOR: complex_krylov
/// Conjugate gradients for Hermitian positive definite `A` (SciPy's `cg` on complex data), with
/// the inner product `⟨x, y⟩ = xᴴ y`.
pub fn cg_complex(a: &dyn ComplexLinearOperator, b: &[C], x0: Option<&[C]>, m: Option<&dyn ComplexLinearOperator>, options: ComplexIterativeOptions) -> Result<ComplexIterativeResult> {
    let mut x = check(a, b, x0)?;
    let tol = (options.rtol * norm2(b)).max(options.atol);
    let max_it = options.max_iterations.unwrap_or(10 * b.len());
    let mut r = residual(a, b, &x);
    let mut history = vec![norm2(&r)];
    let mut z = apply(m, &r);
    let mut p = z.clone();
    let mut rz = dotc(&r, &z);
    let mut it = 0;
    while history[history.len() - 1] > tol && it < max_it {
        let ap = a.matvec(&p);
        let alpha = rz / dotc(&p, &ap);
        axpy(&mut x, alpha, &p);
        axpy(&mut r, -alpha, &ap);
        z = apply(m, &r);
        let rz_new = dotc(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        p.iter_mut().zip(&z).for_each(|(pi, zi)| *pi = zi + beta * *pi);
        it += 1;
        history.push(norm2(&r));
    }
    let converged = history[history.len() - 1] <= tol;
    Ok(ComplexIterativeResult { x, iterations: it, converged, residual_history: history })
}

/// Restarted GMRES (SciPy's `gmres` on complex data): Arnoldi with modified Gram-Schmidt, complex
/// Givens rotations on the Hessenberg matrix, and right preconditioning.
pub fn gmres_complex(a: &dyn ComplexLinearOperator, b: &[C], x0: Option<&[C]>, m: Option<&dyn ComplexLinearOperator>, restart: usize, options: ComplexIterativeOptions) -> Result<ComplexIterativeResult> {
    let mut x = check(a, b, x0)?;
    let n = b.len();
    let restart = restart.clamp(1, n.max(1));
    let tol = (options.rtol * norm2(b)).max(options.atol);
    let max_it = options.max_iterations.unwrap_or(10 * n);
    let mut r = residual(a, b, &x);
    let mut history = vec![norm2(&r)];
    let mut it = 0;
    let zero = C::new(0.0, 0.0);
    while history[history.len() - 1] > tol && it < max_it {
        let beta = norm2(&r);
        let mut basis: Vec<Vec<C>> = vec![r.iter().map(|v| v / beta).collect()];
        let mut h = vec![vec![zero; restart]; restart + 1];
        let (mut cs, mut sn) = (vec![0.0f64; restart], vec![zero; restart]);
        let mut g = vec![zero; restart + 1];
        g[0] = C::new(beta, 0.0);
        let mut k_done = 0;
        for k in 0..restart {
            let mut w = a.matvec(&apply(m, &basis[k]));
            for (j, vj) in basis.iter().enumerate() {
                h[j][k] = dotc(vj, &w);
                let hjk = h[j][k];
                axpy(&mut w, -hjk, vj);
            }
            let hk1 = norm2(&w);
            h[k + 1][k] = C::new(hk1, 0.0);
            // Previous rotations on the new column: [c s; −s̄ c] with real c.
            for j in 0..k {
                let t = h[j][k] * cs[j] + sn[j] * h[j + 1][k];
                h[j + 1][k] = -sn[j].conj() * h[j][k] + h[j + 1][k] * cs[j];
                h[j][k] = t;
            }
            let (f, gg) = (h[k][k], h[k + 1][k]);
            let denom = (f.norm_sqr() + gg.norm_sqr()).sqrt();
            if f.norm() == 0.0 {
                cs[k] = 0.0;
                sn[k] = gg.conj() / gg.norm().max(f64::MIN_POSITIVE);
                h[k][k] = C::new(gg.norm(), 0.0);
            } else {
                let phase = f / f.norm();
                cs[k] = f.norm() / denom;
                sn[k] = phase * gg.conj() / denom;
                h[k][k] = phase * denom;
            }
            h[k + 1][k] = zero;
            g[k + 1] = -sn[k].conj() * g[k];
            g[k] *= cs[k];
            it += 1;
            k_done = k + 1;
            history.push(g[k + 1].norm());
            if g[k + 1].norm() <= tol || it >= max_it {
                break;
            }
            if hk1 == 0.0 {
                break;
            }
            basis.push(w.iter().map(|v| v / hk1).collect());
        }
        let mut y = vec![zero; k_done];
        for i in (0..k_done).rev() {
            let s: C = (i + 1..k_done).map(|j| h[i][j] * y[j]).sum();
            y[i] = (g[i] - s) / h[i][i];
        }
        let mut update = vec![zero; n];
        for (j, yj) in y.iter().enumerate() {
            axpy(&mut update, *yj, &basis[j]);
        }
        let dx = apply(m, &update);
        axpy(&mut x, C::new(1.0, 0.0), &dx);
        r = residual(a, b, &x);
        let last = history.len() - 1;
        history[last] = norm2(&r);
    }
    let converged = history[history.len() - 1] <= tol;
    Ok(ComplexIterativeResult { x, iterations: it, converged, residual_history: history })
}

/// BiCGSTAB (SciPy's `bicgstab` on complex data), left-preconditioned as SciPy's.
pub fn bicgstab_complex(a: &dyn ComplexLinearOperator, b: &[C], x0: Option<&[C]>, m: Option<&dyn ComplexLinearOperator>, options: ComplexIterativeOptions) -> Result<ComplexIterativeResult> {
    let mut x = check(a, b, x0)?;
    let tol = (options.rtol * norm2(b)).max(options.atol);
    let max_it = options.max_iterations.unwrap_or(10 * b.len());
    let mut r = residual(a, b, &x);
    let r_hat = r.clone();
    let mut history = vec![norm2(&r)];
    let one = C::new(1.0, 0.0);
    let zero = C::new(0.0, 0.0);
    let (mut rho, mut alpha, mut omega) = (one, one, one);
    let (mut v, mut p) = (vec![zero; b.len()], vec![zero; b.len()]);
    let mut it = 0;
    while history[history.len() - 1] > tol && it < max_it {
        let rho_new = dotc(&r_hat, &r);
        if rho_new.norm() == 0.0 {
            break;
        }
        let beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        p.iter_mut().zip(r.iter().zip(&v)).for_each(|(pi, (ri, vi))| *pi = ri + beta * (*pi - omega * vi));
        let p_hat = apply(m, &p);
        v = a.matvec(&p_hat);
        alpha = rho / dotc(&r_hat, &v);
        let s: Vec<C> = r.iter().zip(&v).map(|(ri, vi)| ri - alpha * vi).collect();
        it += 1;
        if norm2(&s) <= tol {
            axpy(&mut x, alpha, &p_hat);
            r = s;
            history.push(norm2(&r));
            break;
        }
        let s_hat = apply(m, &s);
        let t = a.matvec(&s_hat);
        omega = dotc(&t, &s) / dotc(&t, &t);
        axpy(&mut x, alpha, &p_hat);
        axpy(&mut x, omega, &s_hat);
        r = s.iter().zip(&t).map(|(si, ti)| si - omega * ti).collect();
        history.push(norm2(&r));
        if omega.norm() == 0.0 {
            break;
        }
    }
    let converged = history[history.len() - 1] <= tol;
    Ok(ComplexIterativeResult { x, iterations: it, converged, residual_history: history })
}
// ANCHOR_END: complex_krylov
