//! Approximate minimum degree ordering (Amestoy, Davis and Duff, 1996) on a quotient graph.

use super::formats::CsrMatrix;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

// ANCHOR: amd
/// A minimum-degree ordering of the symmetric pattern of `A + Aᵀ` (SciPy's `MMD_AT_PLUS_A` is the
/// same idea): repeatedly eliminate a vertex of least degree in the elimination graph.
///
/// The graph is never formed. Eliminating a vertex turns it into an *element*, standing for the
/// clique of its neighbours, and a vertex's degree is bounded using the sizes of the elements it
/// belongs to (Amestoy, Davis and Duff's *approximate* degree), so one elimination costs work
/// proportional to the size of the new element and not to the square of it. Elements contained in
/// a new one are absorbed, vertices left with the same neighbours are merged into one weighted
/// *supervariable* and eliminated together, and a vertex whose only neighbour is the new element
/// is eliminated with it. Ties go to the lowest index.
///
/// Returns `q` with `q[k]` the vertex eliminated `k`-th.
pub fn minimum_degree(a: &CsrMatrix) -> Vec<usize> {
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
    for l in adj.iter_mut() {
        l.sort_unstable();
        l.dedup();
    }
    amd_graph(&adj, &vec![false; n])
}
// ANCHOR_END: amd

/// Approximate minimum degree on an undirected graph given by sorted, duplicate-free adjacency
/// lists. Vertices with `frozen[v]` are never eliminated and do not appear in the result, but they
/// take part in the degrees: ordering a piece of a graph together with the vertices around it,
/// which come later, is how nested dissection orders its leaves ("halo" minimum degree).
pub(super) fn amd_graph(adj: &[Vec<usize>], frozen: &[bool]) -> Vec<usize> {
    let n = adj.len();
    let mut vadj: Vec<Vec<usize>> = adj.to_vec();
    let mut velem: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_vars: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_alive = vec![false; n];
    let mut alive = vec![true; n];
    let mut weight = vec![1usize; n];
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut degree: Vec<usize> = adj.iter().map(|l| l.len()).collect();
    let mut remaining = n; // the total weight of the variables not yet eliminated
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = (0..n).filter(|&v| !frozen[v]).map(|v| Reverse((degree[v], v))).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut tag = vec![usize::MAX; n];
    let mut wstamp = vec![usize::MAX; n];
    let mut w = vec![0usize; n];
    let mut step = 0usize;
    while let Some(Reverse((d, p))) = heap.pop() {
        if !alive[p] || degree[p] != d {
            continue; // a stale entry
        }
        step += 1;
        // The new element: the neighbours of p, directly and through its elements.
        tag[p] = step;
        let mut lp: Vec<usize> = Vec::new();
        for &j in &vadj[p] {
            if alive[j] && tag[j] != step {
                tag[j] = step;
                lp.push(j);
            }
        }
        for &e in &velem[p] {
            if !elem_alive[e] {
                continue;
            }
            for &j in &elem_vars[e] {
                if alive[j] && tag[j] != step {
                    tag[j] = step;
                    lp.push(j);
                }
            }
            elem_alive[e] = false; // absorbed
            elem_vars[e] = Vec::new();
        }
        alive[p] = false;
        remaining -= weight[p];
        order.push(p);
        order.extend(members[p].iter().copied());
        vadj[p] = Vec::new();
        velem[p] = Vec::new();
        lp.sort_unstable();
        elem_alive[p] = true;
        let lp_weight: usize = lp.iter().map(|&j| weight[j]).sum();
        // Within Lp, drop the neighbours the new element now covers, and the absorbed elements.
        for &j in &lp {
            vadj[j].retain(|&k| alive[k] && tag[k] != step);
            velem[j].retain(|&e| elem_alive[e]);
            velem[j].push(p);
        }
        // |Le \ Lp| (weighted) for every other element that meets Lp.
        for &j in &lp {
            for &e in &velem[j] {
                if e == p {
                    continue;
                }
                if wstamp[e] != step {
                    wstamp[e] = step;
                    elem_vars[e].retain(|&k| alive[k]);
                    w[e] = elem_vars[e].iter().map(|&k| weight[k]).sum();
                }
                w[e] -= weight[j];
            }
        }
        // Aggressive absorption, then the approximate degrees.
        let mut survivors: Vec<usize> = Vec::with_capacity(lp.len());
        for &j in &lp {
            let mut sum = 0usize;
            let mut kept = Vec::with_capacity(velem[j].len());
            for &e in &velem[j] {
                if e == p {
                    kept.push(e);
                } else if w[e] == 0 {
                    elem_alive[e] = false; // Le is contained in Lp
                } else {
                    sum += w[e];
                    kept.push(e);
                }
            }
            velem[j] = kept;
            let others = lp_weight - weight[j];
            let avars: usize = vadj[j].iter().map(|&k| weight[k]).sum();
            // A vertex whose only neighbour is the new element can be eliminated with it.
            if !frozen[j] && vadj[j].is_empty() && velem[j].len() == 1 {
                alive[j] = false;
                remaining -= weight[j];
                order.push(j);
                order.extend(members[j].iter().copied());
                continue;
            }
            degree[j] = (remaining - weight[j]).min(degree[j] + others).min(avars + others + sum);
            survivors.push(j);
        }
        elem_vars[p] = survivors.clone();
        // Vertices with identical neighbours become one supervariable.
        let mut buckets: BTreeMap<(usize, usize, usize), Vec<usize>> = BTreeMap::new();
        for &j in &survivors {
            vadj[j].sort_unstable();
            velem[j].sort_unstable();
            let hash = vadj[j].iter().chain(velem[j].iter()).fold(0usize, |h, &x| h.wrapping_add(x.wrapping_mul(2654435761)));
            buckets.entry((vadj[j].len(), velem[j].len(), hash)).or_default().push(j);
        }
        for group in buckets.values().filter(|g| g.len() > 1) {
            for (x, &i) in group.iter().enumerate() {
                if !alive[i] {
                    continue;
                }
                for &k in &group[x + 1..] {
                    if alive[k] && frozen[i] == frozen[k] && vadj[i] == vadj[k] && velem[i] == velem[k] {
                        weight[i] += weight[k];
                        let moved = std::mem::take(&mut members[k]);
                        members[i].push(k);
                        members[i].extend(moved);
                        alive[k] = false;
                        degree[i] = degree[i].saturating_sub(weight[k]);
                    }
                }
            }
        }
        for &j in &survivors {
            if alive[j] && !frozen[j] {
                heap.push(Reverse((degree[j], j)));
            }
        }
    }
    order
}
