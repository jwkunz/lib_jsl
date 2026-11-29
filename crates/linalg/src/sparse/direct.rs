//! Direct sparse solvers: a left-looking sparse LU factorisation with partial pivoting
//! (Gilbert and Peierls), a fill-reducing reverse Cuthill-McKee ordering, and `spsolve`.

use super::amd::minimum_degree;
use super::formats::{CscMatrix, CsrMatrix};
use crate::error::{LinalgError, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet, VecDeque};

// ANCHOR: rcm
/// The reverse Cuthill-McKee ordering of the symmetric pattern of `A + Aᵀ` (SciPy's
/// `reverse_cuthill_mckee`): a breadth-first search from a vertex of low degree in each
/// connected component, visiting neighbours by increasing degree, then reversed. It concentrates
/// the entries near the diagonal (reduces the bandwidth), which limits fill-in during elimination.
pub fn reverse_cuthill_mckee(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows.max(a.ncols);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..a.nrows {
        for p in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[p];
            if i != j {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for list in adj.iter_mut() {
        list.sort_unstable();
        list.dedup();
    }
    let degree: Vec<usize> = adj.iter().map(|l| l.len()).collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&v| degree[v]);
    for &start in &by_degree {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(v) = queue.pop_front() {
            order.push(v);
            let mut next: Vec<usize> = adj[v].iter().copied().filter(|&w| !visited[w]).collect();
            next.sort_by_key(|&w| degree[w]);
            for w in next {
                visited[w] = true;
                queue.push_back(w);
            }
        }
    }
    order.reverse();
    order
}
// ANCHOR_END: rcm

// ANCHOR: minimum_degree_exact
/// The textbook minimum-degree ordering of the symmetric pattern of `A + Aᵀ`: repeatedly eliminate a vertex of least degree in the elimination graph, where
/// eliminating a vertex joins all its neighbours into a clique (the fill it would create). Ties go
/// to the lowest index. This is the textbook algorithm on an explicit graph with a lazily updated
/// priority queue; AMD and MMD reach similar orderings faster with quotient graphs,
/// supervariables and approximate degrees.
pub fn minimum_degree_exact(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows.max(a.ncols);
    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    for i in 0..a.nrows {
        for p in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[p];
            if i != j {
                adj[i].insert(j);
                adj[j].insert(i);
            }
        }
    }
    minimum_degree_graph(adj)
}

/// Minimum degree on an explicit undirected graph given by adjacency sets.
pub(super) fn minimum_degree_graph(mut adj: Vec<HashSet<usize>>) -> Vec<usize> {
    let n = adj.len();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = (0..n).map(|v| Reverse((adj[v].len(), v))).collect();
    let mut eliminated = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((d, v))) = heap.pop() {
        if eliminated[v] || adj[v].len() != d {
            continue; // a stale entry
        }
        eliminated[v] = true;
        order.push(v);
        let mut nbrs: Vec<usize> = adj[v].drain().collect();
        nbrs.sort_unstable();
        for &u in &nbrs {
            adj[u].remove(&v);
        }
        for (x, &u) in nbrs.iter().enumerate() {
            for &w in &nbrs[x + 1..] {
                adj[u].insert(w);
                adj[w].insert(u);
            }
        }
        for &u in &nbrs {
            heap.push(Reverse((adj[u].len(), u)));
        }
    }
    order
}
// ANCHOR_END: minimum_degree_exact

/// The bandwidth `max |i − j|` over the stored entries of `A` with rows and columns permuted by
/// `perm` (`perm[k]` is the original index placed at position `k`).
pub fn bandwidth(a: &CsrMatrix, perm: Option<&[usize]>) -> usize {
    let n = a.nrows;
    let mut pos: Vec<usize> = (0..n).collect();
    if let Some(p) = perm {
        for (k, &v) in p.iter().enumerate() {
            pos[v] = k;
        }
    }
    let mut b = 0;
    for i in 0..n {
        for p in a.indptr[i]..a.indptr[i + 1] {
            b = b.max(pos[i].abs_diff(pos[a.indices[p]]));
        }
    }
    b
}

/// Column orderings for [`SparseLu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordering {
    /// The columns in their natural order.
    Natural,
    /// Reverse Cuthill-McKee on the pattern of `A + Aᵀ`.
    ReverseCuthillMcKee,
    /// Minimum degree on the pattern of `A + Aᵀ` (the default of [`spsolve`]).
    MinimumDegree,
}

/// A sparse LU factorisation `P A Q = L U` (SciPy's `splu`, with its own algorithm).
#[derive(Clone, Debug)]
pub struct SparseLu {
    n: usize,
    /// Column `k` of L: (original row, value), the unit diagonal stored first.
    l: Vec<Vec<(usize, f64)>>,
    /// Column `k` of U: (step, value), the diagonal last.
    u: Vec<Vec<(usize, f64)>>,
    /// The original row pivoted at each step.
    pivot_row: Vec<usize>,
    /// The column order.
    q: Vec<usize>,
}

// ANCHOR: splu
impl SparseLu {
    /// Factorises a square sparse matrix column by column (left-looking): each column of `A Q` is
    /// solved against the columns of `L` found so far, visiting only the rows its pattern can
    /// reach in the graph of `L` (found by a depth-first search, which also gives a valid order),
    /// and the largest remaining entry becomes the pivot.
    pub fn factor(a: &CsrMatrix, ordering: Ordering) -> Result<SparseLu> {
        let n = a.nrows;
        if a.ncols != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let q = match ordering {
            Ordering::Natural => (0..n).collect(),
            Ordering::ReverseCuthillMcKee => reverse_cuthill_mckee(a),
            Ordering::MinimumDegree => minimum_degree(a),
        };
        SparseLu::factor_with_order(a, &q)
    }

    /// As [`SparseLu::factor`], with the column order given explicitly: `q[k]` is the original
    /// column eliminated at step `k`. This takes the orderings that are separate functions,
    /// [`colamd`](super::colamd) and [`nested_dissection`](super::nested_dissection), or any other
    /// permutation.
    pub fn factor_with_order(a: &CsrMatrix, q: &[usize]) -> Result<SparseLu> {
        let n = a.nrows;
        if a.ncols != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let mut seen = vec![false; n];
        if q.len() != n || q.iter().any(|&c| c >= n || std::mem::replace(&mut seen[c], true)) {
            return Err(LinalgError::Shape(format!("the column order must be a permutation of 0..{n}")));
        }
        let q = q.to_vec();
        let csc: CscMatrix = a.to_csc();
        let scale = a.data.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
        let mut l: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut u: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut pinv: Vec<Option<usize>> = vec![None; n];
        let mut pivot_row = Vec::with_capacity(n);
        let mut x = vec![0.0; n];
        let mut mark = vec![usize::MAX; n];
        for (k, &col) in q.iter().enumerate() {
            // Depth-first search for the reach of the column's pattern in the graph of L.
            let mut topo: Vec<usize> = Vec::new();
            let mut stack: Vec<(usize, usize)> = Vec::new();
            for p in csc.indptr[col]..csc.indptr[col + 1] {
                let r = csc.indices[p];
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
            for p in csc.indptr[col]..csc.indptr[col + 1] {
                x[csc.indices[p]] = csc.data[p];
            }
            // Sparse triangular solve in reverse postorder.
            for &r in topo.iter().rev() {
                if let Some(j) = pinv[r] {
                    let ujk = x[r];
                    for &(i, lij) in &l[j][1..] {
                        x[i] -= lij * ujk;
                    }
                }
            }
            // Split into U (pivoted rows) and the candidates for L.
            let mut ucol = Vec::new();
            let mut best: Option<(usize, f64)> = None;
            for &r in &topo {
                match pinv[r] {
                    Some(j) => {
                        if x[r] != 0.0 {
                            ucol.push((j, x[r]));
                        }
                    }
                    None => {
                        if best.is_none_or(|(_, v)| x[r].abs() > v.abs()) {
                            best = Some((r, x[r]));
                        }
                    }
                }
            }
            let Some((piv, d)) = best.filter(|(_, v)| v.abs() > f64::EPSILON * scale * 1e-3) else {
                return Err(LinalgError::Singular(k));
            };
            if d == 0.0 {
                return Err(LinalgError::Singular(k));
            }
            ucol.sort_by_key(|e| e.0);
            ucol.push((k, d));
            let mut lcol = vec![(piv, 1.0)];
            for &r in &topo {
                if pinv[r].is_none() && r != piv && x[r] != 0.0 {
                    lcol.push((r, x[r] / d));
                }
            }
            for &r in &topo {
                x[r] = 0.0;
            }
            pinv[piv] = Some(k);
            pivot_row.push(piv);
            l.push(lcol);
            u.push(ucol);
        }
        Ok(SparseLu { n, l, u, pivot_row, q })
    }

    // ANCHOR: refactor
    /// The factorisation of a matrix `a` with the same sparsity pattern as the one factored to make
    /// `self` but new values (the Newton matrices of an ODE solver, the Jacobians of a nonlinear
    /// solve), keeping the column order, the pivot rows and the structure of `L` and `U`: no
    /// search for the reach of each column, only the numerical updates. Where a pivot is smaller
    /// than a tenth of the largest candidate in its column (the pivot sequence is no longer a good
    /// one), or an update would land outside the stored structure, the result is
    /// [`LinalgError::Singular`] and the caller factors from scratch with
    /// [`SparseLu::factor_with_order`].
    pub fn refactor(&self, a: &CsrMatrix) -> Result<SparseLu> {
        let n = self.n;
        if a.nrows != n || a.ncols != n {
            return Err(LinalgError::NotSquare { rows: a.nrows, cols: a.ncols });
        }
        let csc: CscMatrix = a.to_csc();
        let mut out = self.clone();
        let mut x = vec![0.0; n];
        let mut mark = vec![usize::MAX; n];
        for k in 0..n {
            let col = self.q[k];
            // The rows this column may touch: those of U (as pivot rows), the pivot, and L.
            let (u_col, l_col) = (&self.u[k], &self.l[k]);
            for &(j, _) in &u_col[..u_col.len() - 1] {
                mark[self.pivot_row[j]] = k;
            }
            for &(i, _) in l_col {
                mark[i] = k;
            }
            for p in csc.indptr[col]..csc.indptr[col + 1] {
                let r = csc.indices[p];
                if mark[r] != k {
                    return Err(LinalgError::Singular(k));
                }
                x[r] = csc.data[p];
            }
            // U's entries in increasing step order: the triangular solve against the earlier columns.
            for e in 0..u_col.len() - 1 {
                let j = u_col[e].0;
                let ujk = x[self.pivot_row[j]];
                out.u[k][e].1 = ujk;
                for &(i, lij) in &out.l[j][1..] {
                    if mark[i] != k {
                        return Err(LinalgError::Singular(k));
                    }
                    x[i] -= lij * ujk;
                }
            }
            let piv = l_col[0].0;
            let d = x[piv];
            let biggest = l_col.iter().map(|&(i, _)| x[i].abs()).fold(0.0, f64::max);
            if d == 0.0 || d.is_nan() || d.abs() < 0.1 * biggest {
                return Err(LinalgError::Singular(k));
            }
            *out.u[k].last_mut().expect("diagonal") = (k, d);
            for (e, &(i, _)) in l_col.iter().enumerate().skip(1) {
                out.l[k][e].1 = x[i] / d;
            }
            for &(j, _) in &u_col[..u_col.len() - 1] {
                x[self.pivot_row[j]] = 0.0;
            }
            for &(i, _) in l_col {
                x[i] = 0.0;
            }
        }
        Ok(out)
    }
    // ANCHOR_END: refactor

    /// Solves `A x = b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(LinalgError::Shape(format!("right-hand side of length {}, expected {}", b.len(), self.n)));
        }
        // Forward: L y = P b, in step order.
        let mut w = b.to_vec();
        let mut y = vec![0.0; self.n];
        for j in 0..self.n {
            let yj = w[self.pivot_row[j]];
            y[j] = yj;
            for &(i, lij) in &self.l[j][1..] {
                w[i] -= lij * yj;
            }
        }
        // Backward: U z = y.
        for j in (0..self.n).rev() {
            let (_, ujj) = *self.u[j].last().expect("diagonal");
            let zj = y[j] / ujj;
            y[j] = zj;
            for &(i, uij) in &self.u[j][..self.u[j].len() - 1] {
                y[i] -= uij * zj;
            }
        }
        let mut x = vec![0.0; self.n];
        for (k, &col) in self.q.iter().enumerate() {
            x[col] = y[k];
        }
        Ok(x)
    }

    /// The floating-point operations of the factorisation: for each pivot, one division per entry
    /// below it and a multiply and an add per entry of its rank-one update, so
    /// `ℓₖ + 2 ℓₖ uₖ` with `ℓₖ` the entries of `L` below the pivot and `uₖ` those of `U` to its
    /// right. A measure of the cost an ordering leads to, independent of the machine.
    pub fn flops(&self) -> f64 {
        let n = self.n;
        // The number of entries of row k of U (right of the diagonal), from the columns of U.
        let mut right = vec![0usize; n];
        for col in &self.u {
            for &(i, _) in &col[..col.len() - 1] {
                right[i] += 1;
            }
        }
        (0..n).map(|k| 2.0 * (self.l[k].len() - 1) as f64 * right[k] as f64 + (self.l[k].len() - 1) as f64).sum()
    }

    /// The number of stored entries of `L` and `U` together (the fill).
    pub fn nnz(&self) -> usize {
        self.l.iter().map(|c| c.len()).sum::<usize>() + self.u.iter().map(|c| c.len()).sum::<usize>()
    }
}
// ANCHOR_END: splu

/// Solves the sparse system `A x = b` (SciPy's `spsolve`) by a sparse LU factorisation with the
/// minimum-degree column ordering.
pub fn spsolve(a: &CsrMatrix, b: &[f64]) -> Result<Vec<f64>> {
    SparseLu::factor(a, Ordering::MinimumDegree)?.solve(b)
}
