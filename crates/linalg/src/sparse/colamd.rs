//! Column approximate minimum degree ordering (Davis, Gilbert, Larimore and Ng, 2004), the default
//! column ordering of SciPy's `splu`. Unlike minimum degree on `A + Aᵀ` it works on the pattern of
//! `AᵀA` without forming it, so it suits unsymmetric and rectangular matrices.

use super::formats::CsrMatrix;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

// ANCHOR: colamd
/// A column ordering of `A` that approximately minimises the fill of the Cholesky factor of
/// `AᵀA`, and so bounds the fill of the LU factors of `A Q` under any row pivoting (SciPy's
/// `COLAMD`).
///
/// The rows of `A` start as *elements*, the cliques they create in the graph of `AᵀA`. Eliminating
/// a column merges the elements that contain it into one new element; the degree of a column is
/// then bounded by the sizes of the elements it belongs to, without forming any clique. Elements
/// contained in a new element are absorbed, and columns with identical patterns are merged into one
/// weighted *supercolumn* and eliminated together. Rows and columns with more than
/// `max(16, 10 √n)` entries are ignored (dense columns are placed last), as in the reference
/// implementation.
///
/// Returns `q` with `q[k]` the original column placed at position `k`; `q` has length `ncols`.
pub fn colamd(a: &CsrMatrix) -> Vec<usize> {
    let (m, n) = (a.nrows, a.ncols);
    let dense_row = ((10.0 * (n as f64).sqrt()) as usize).max(16);
    let dense_col = ((10.0 * (m.min(n) as f64).sqrt()) as usize).max(16);

    // Patterns: rows are the initial elements.
    let mut row_cols: Vec<Vec<usize>> = Vec::with_capacity(m + n);
    let mut alive_row: Vec<bool> = Vec::with_capacity(m + n);
    for i in 0..m {
        let mut c: Vec<usize> = a.indices[a.indptr[i]..a.indptr[i + 1]].to_vec();
        c.sort_unstable();
        c.dedup();
        alive_row.push(!c.is_empty() && c.len() <= dense_row);
        if c.len() > dense_row {
            c.clear();
        }
        row_cols.push(c);
    }
    let mut count = vec![0usize; n];
    for c in row_cols.iter().flatten() {
        count[*c] += 1;
    }
    let mut col_alive = vec![true; n];
    // Dense columns (the sparser first) and then empty ones go last.
    let mut tail: Vec<usize> = (0..n).filter(|&j| count[j] == 0 || count[j] > dense_col).collect();
    tail.sort_by_key(|&j| (count[j] == 0, count[j], j));
    for &j in &tail {
        col_alive[j] = false;
    }

    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, cols) in row_cols.iter().enumerate() {
        if !alive_row[i] {
            continue;
        }
        for &j in cols {
            if col_alive[j] {
                col_rows[j].push(i);
            }
        }
    }
    for r in 0..m {
        row_cols[r].retain(|&j| col_alive[j]);
    }
    let mut weight = vec![1usize; n];
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut remaining = col_alive.iter().filter(|&&x| x).count();
    let mut score = vec![0usize; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for j in 0..n {
        if col_alive[j] {
            score[j] = col_rows[j].iter().map(|&r| row_cols[r].len() - 1).sum::<usize>().min(remaining.saturating_sub(1));
            heap.push(Reverse((score[j], j)));
        }
    }

    let mut elem_cols: Vec<Vec<usize>> = Vec::new(); // the columns eliminated with each element
    let mut parent: Vec<usize> = Vec::new(); // the element that absorbed it, or MAX
    let mut tag = vec![usize::MAX; n];
    let mut wstamp: Vec<usize> = vec![usize::MAX; m + n];
    let mut w: Vec<usize> = vec![0; m + n];
    let mut step = 0usize;
    while let Some(Reverse((s, p))) = heap.pop() {
        if !col_alive[p] || score[p] != s {
            continue; // a stale entry
        }
        step += 1;
        let t = elem_cols.len();
        let mut cols_of_t = vec![p];
        cols_of_t.extend(members[p].iter().copied());
        elem_cols.push(cols_of_t);
        parent.push(usize::MAX);
        // The new element Lp: the union of the elements containing the pivot column.
        let rows_p: Vec<usize> = col_rows[p].iter().copied().filter(|&r| alive_row[r]).collect();
        let mut lp: Vec<usize> = Vec::new();
        tag[p] = step;
        for &r in &rows_p {
            for &c in &row_cols[r] {
                if col_alive[c] && tag[c] != step {
                    tag[c] = step;
                    lp.push(c);
                }
            }
            alive_row[r] = false;
            row_cols[r] = Vec::new();
            if r >= m {
                parent[r - m] = t;
            }
        }
        col_alive[p] = false;
        remaining -= weight[p];
        lp.sort_unstable();
        let e = row_cols.len();
        let lp_weight: usize = lp.iter().map(|&j| weight[j]).sum();
        row_cols.push(lp.clone());
        alive_row.push(true);
        for &j in &lp {
            col_rows[j].retain(|&r| alive_row[r]);
            col_rows[j].push(e);
        }
        // |Le \ Lp|, weighted, for every other element that meets Lp.
        for &j in &lp {
            for &r in &col_rows[j] {
                if r == e {
                    continue;
                }
                if wstamp[r] != step {
                    wstamp[r] = step;
                    row_cols[r].retain(|&c| col_alive[c]);
                    w[r] = row_cols[r].iter().map(|&c| weight[c]).sum();
                }
                w[r] -= weight[j];
            }
        }
        // Aggressive absorption, and the approximate degrees.
        for &j in &lp {
            let mut sum = 0usize;
            let mut kept = Vec::with_capacity(col_rows[j].len());
            for &r in &col_rows[j] {
                if r == e {
                    kept.push(r);
                } else if w[r] == 0 {
                    alive_row[r] = false; // Le is contained in Lp
                    if r >= m {
                        parent[r - m] = t;
                    }
                } else {
                    sum += w[r];
                    kept.push(r);
                }
            }
            col_rows[j] = kept;
            let others = lp_weight - weight[j];
            score[j] = (remaining - weight[j]).min(score[j] + others).min(sum + others);
        }
        // Columns with identical patterns become one supercolumn.
        let mut buckets: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for &j in &lp {
            col_rows[j].sort_unstable();
            let hash = col_rows[j].iter().fold(0usize, |h, &r| h.wrapping_add(r.wrapping_mul(2654435761)));
            buckets.entry((col_rows[j].len(), hash)).or_default().push(j);
        }
        for group in buckets.values().filter(|g| g.len() > 1) {
            for (x, &i) in group.iter().enumerate() {
                if !col_alive[i] {
                    continue;
                }
                for &k in &group[x + 1..] {
                    if col_alive[k] && col_rows[i] == col_rows[k] {
                        weight[i] += weight[k];
                        let moved = std::mem::take(&mut members[k]);
                        members[i].push(k);
                        members[i].extend(moved);
                        col_alive[k] = false;
                        score[i] = score[i].saturating_sub(weight[k]);
                    }
                }
            }
        }
        for &j in &lp {
            if col_alive[j] {
                heap.push(Reverse((score[j], j)));
            }
        }
    }
    // Postorder the assembly tree: every element after the elements it absorbed, each subtree
    // contiguous. The fill is the same; the order is the one a supernodal factorisation wants.
    let count = elem_cols.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); count];
    let mut roots = Vec::new();
    for t in 0..count {
        if parent[t] == usize::MAX {
            roots.push(t);
        } else {
            children[parent[t]].push(t);
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(n);
    for &root in &roots {
        let mut stack = vec![(root, 0usize)];
        while let Some((t, next)) = stack.pop() {
            if next < children[t].len() {
                stack.push((t, next + 1));
                stack.push((children[t][next], 0));
            } else {
                order.extend(elem_cols[t].iter().copied());
            }
        }
    }
    order.extend(tail);
    debug_assert_eq!(order.len(), n);
    order
}

// ANCHOR: symamd
/// A column ordering for a symmetric matrix (SYMAMD): `colamd` applied to a matrix with one row,
/// holding the two columns `i` and `j`, for each off-diagonal pair `a_ij ≠ 0`, whose `AᵀA` has the
/// pattern of `A + Aᵀ`. It is a minimum-degree ordering of the symmetric graph, found by the
/// COLAMD machinery, with its handling of dense vertices.
pub fn symamd(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows.max(a.ncols);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..a.nrows {
        for p in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[p];
            if i != j {
                pairs.push((i.min(j), i.max(j)));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let (mut rows, mut cols) = (Vec::with_capacity(2 * pairs.len()), Vec::with_capacity(2 * pairs.len()));
    for (k, &(i, j)) in pairs.iter().enumerate() {
        rows.extend([k, k]);
        cols.extend([i, j]);
    }
    let edges = CsrMatrix::from_triplets(pairs.len(), n, &rows, &cols, &vec![1.0; rows.len()]).expect("a valid pattern");
    colamd(&edges)
}
// ANCHOR_END: symamd
// ANCHOR_END: colamd
