//! Nested dissection ordering (George, 1973) by multilevel graph bisection: coarsen by heavy-edge
//! matching, bisect the coarsest graph by greedy growth, and refine the cut at every level with
//! Fiduccia-Mattheyses passes (the scheme of METIS, in simple form).

use super::amd::amd_graph;
use super::formats::CsrMatrix;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

/// A graph with vertex and edge weights, as adjacency lists of `(neighbour, edge weight)`.
#[derive(Clone)]
struct Graph {
    adj: Vec<Vec<(usize, i64)>>,
    vw: Vec<i64>,
}

impl Graph {
    fn n(&self) -> usize {
        self.adj.len()
    }

    fn total(&self) -> i64 {
        self.vw.iter().sum()
    }

    /// The subgraph induced by `vertices` (ids in `self`), with vertex `k` of the result being
    /// `vertices[k]`.
    fn induced(&self, vertices: &[usize]) -> Graph {
        let mut local = vec![usize::MAX; self.n()];
        for (k, &v) in vertices.iter().enumerate() {
            local[v] = k;
        }
        let adj = vertices.iter().map(|&v| self.adj[v].iter().filter(|&&(w, _)| local[w] != usize::MAX).map(|&(w, e)| (local[w], e)).collect()).collect();
        Graph { adj, vw: vertices.iter().map(|&v| self.vw[v]).collect() }
    }
}

// ANCHOR: nested_dissection
/// A nested dissection ordering of the symmetric pattern of `A + Aᵀ`: a small vertex *separator*
/// splits the graph into two parts that no longer touch, each part is ordered recursively, and the
/// separator is numbered last. Eliminating the parts independently confines the fill to each part
/// and to the separator; on an `n × n` grid the fill is `O(N log N)` for `N = n²` unknowns, against
/// `O(N^1.5)` for banded and minimum-degree orderings. Pieces of at most 800 vertices, and the
/// separators, are ordered by approximate minimum degree, with the vertices still to come as a
/// frozen halo.
///
/// The separators come from a multilevel bisection: the graph is coarsened by matching heavy edges,
/// bisected by growing a region from a vertex until it holds half the weight, and refined at each
/// level by Fiduccia-Mattheyses moves. The edge cut is turned into a vertex separator by a minimum
/// vertex cover of the cut edges (König's theorem). Returns `q` with `q[k]` the vertex numbered
/// `k`-th.
pub fn nested_dissection(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows.max(a.ncols);
    let mut gadj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..a.nrows {
        for p in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[p];
            if i != j {
                gadj[i].push(j);
                gadj[j].push(i);
            }
        }
    }
    for l in gadj.iter_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let graph = Graph { adj: gadj.iter().map(|l| l.iter().map(|&w| (w, 1)).collect()).collect(), vw: vec![1; n] };
    let ids: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    let mut done = vec![false; n];
    dissect(&graph, &ids, &gadj, &mut done, &mut order);
    order
}
// ANCHOR_END: nested_dissection

const LEAF: usize = 800;

/// Orders the vertices `ids` by approximate minimum degree, together with the neighbours they have
/// among the vertices not yet ordered, which are never eliminated here but count in the degrees
/// (*halo* minimum degree): the vertices still to come are the separators above, and ignoring
/// them would order the piece as if nothing connected it to them.
fn order_piece(ids: &[usize], gadj: &[Vec<usize>], done: &[bool]) -> Vec<usize> {
    let mut local: HashMap<usize, usize> = ids.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    let mut all: Vec<usize> = ids.to_vec();
    for &v in ids {
        for &w in &gadj[v] {
            if !done[w] && !local.contains_key(&w) {
                local.insert(w, all.len());
                all.push(w);
            }
        }
    }
    let adj: Vec<Vec<usize>> = all
        .iter()
        .map(|&v| {
            let mut l: Vec<usize> = gadj[v].iter().filter_map(|w| local.get(w).copied()).collect();
            l.sort_unstable();
            l
        })
        .collect();
    let frozen: Vec<bool> = (0..all.len()).map(|k| k >= ids.len()).collect();
    amd_graph(&adj, &frozen).into_iter().map(|k| all[k]).collect()
}

/// Orders the graph `g` whose vertex `k` is the original vertex `ids[k]`, appending to `out`.
fn dissect(g: &Graph, ids: &[usize], gadj: &[Vec<usize>], done: &mut [bool], out: &mut Vec<usize>) {
    let n = g.n();
    if n == 0 {
        return;
    }
    let finish = |piece: &[usize], done: &mut [bool], out: &mut Vec<usize>| {
        let ordered = order_piece(piece, gadj, done);
        for &v in &ordered {
            done[v] = true;
        }
        out.extend(ordered);
    };
    let comps = components(g);
    if comps.len() > 1 {
        for c in comps {
            let sub = g.induced(&c);
            let sub_ids: Vec<usize> = c.iter().map(|&v| ids[v]).collect();
            dissect(&sub, &sub_ids, gadj, done, out);
        }
        return;
    }
    if n <= LEAF {
        finish(ids, done, out);
        return;
    }
    let part = bisect(g);
    let sep = separator(g, &part);
    let in_sep: HashSet<usize> = sep.iter().copied().collect();
    let side = |s: u8| -> Vec<usize> { (0..n).filter(|&v| part[v] == s && !in_sep.contains(&v)).collect() };
    let (left, right) = (side(0), side(1));
    if left.is_empty() || right.is_empty() {
        // No useful split: finish with minimum degree.
        finish(ids, done, out);
        return;
    }
    for part_vertices in [left, right] {
        let sub = g.induced(&part_vertices);
        let sub_ids: Vec<usize> = part_vertices.iter().map(|&v| ids[v]).collect();
        dissect(&sub, &sub_ids, gadj, done, out);
    }
    // The separator last, by halo minimum degree among what is still to come.
    let sep_ids: Vec<usize> = sep.iter().map(|&v| ids[v]).collect();
    finish(&sep_ids, done, out);
}

fn components(g: &Graph) -> Vec<Vec<usize>> {
    let n = g.n();
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for s in 0..n {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut comp = vec![s];
        let mut head = 0;
        while head < comp.len() {
            let v = comp[head];
            head += 1;
            for &(w, _) in &g.adj[v] {
                if !seen[w] {
                    seen[w] = true;
                    comp.push(w);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// A balanced two-way partition of a connected graph, by the multilevel scheme.
fn bisect(g: &Graph) -> Vec<u8> {
    let mut levels: Vec<(Graph, Vec<usize>)> = Vec::new();
    let mut cur = g.clone();
    while cur.n() > 40 {
        let (coarse, map) = coarsen(&cur);
        if coarse.n() as f64 > 0.92 * cur.n() as f64 {
            break;
        }
        levels.push((cur, map));
        cur = coarse;
    }
    let mut part = initial_partition(&cur);
    while let Some((fine, map)) = levels.pop() {
        part = map.iter().map(|&c| part[c]).collect();
        refine(&fine, &mut part);
        cur = fine;
    }
    let _ = cur;
    part
}

/// Heavy-edge matching: visit vertices in random order and pair each with the unmatched
/// neighbour across its heaviest edge; matched pairs become one coarse vertex.
fn coarsen(g: &Graph) -> (Graph, Vec<usize>) {
    let n = g.n();
    // A fixed pseudo-random visiting order (so the result is reproducible), as ties in a regular
    // graph would otherwise match along one direction and make the coarse graphs lopsided.
    let mut state = 0x9E3779B97F4A7C15u64 ^ n as u64;
    let mut by_degree: Vec<usize> = (0..n).collect();
    for k in (1..n).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        by_degree.swap(k, (state >> 33) as usize % (k + 1));
    }
    let mut map = vec![usize::MAX; n];
    let mut count = 0;
    for &v in &by_degree {
        if map[v] != usize::MAX {
            continue;
        }
        let mate = g.adj[v].iter().filter(|&&(w, _)| map[w] == usize::MAX && w != v).max_by_key(|&&(w, e)| (e, Reverse(w))).map(|&(w, _)| w);
        map[v] = count;
        if let Some(w) = mate {
            map[w] = count;
        }
        count += 1;
    }
    let mut vw = vec![0i64; count];
    let mut edges: Vec<std::collections::BTreeMap<usize, i64>> = vec![Default::default(); count];
    for v in 0..n {
        vw[map[v]] += g.vw[v];
        for &(w, e) in &g.adj[v] {
            if map[w] != map[v] {
                *edges[map[v]].entry(map[w]).or_insert(0) += e;
            }
        }
    }
    (Graph { adj: edges.into_iter().map(|m| m.into_iter().collect()).collect(), vw }, map)
}

/// Bisects a small graph: grow a region by breadth-first search from each of a few seeds until it
/// holds half the weight, refine, and keep the smallest cut.
fn initial_partition(g: &Graph) -> Vec<u8> {
    let n = g.n();
    let half = g.total() / 2;
    // Seeds: the far end of a double breadth-first search, then spread-out vertices.
    let far = |s: usize| -> usize {
        let mut dist = vec![usize::MAX; n];
        dist[s] = 0;
        let mut queue = VecDeque::from([s]);
        let mut last = s;
        while let Some(v) = queue.pop_front() {
            last = v;
            for &(w, _) in &g.adj[v] {
                if dist[w] == usize::MAX {
                    dist[w] = dist[v] + 1;
                    queue.push_back(w);
                }
            }
        }
        last
    };
    let a = far(0);
    let mut seeds = vec![a, far(a)];
    let mut state = 12345u64;
    for _ in 0..10 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seeds.push((state >> 33) as usize % n);
    }
    let mut best: Option<(i64, Vec<u8>)> = None;
    for &seed in &seeds {
        let mut part = vec![1u8; n];
        let mut weight = 0;
        let mut queue = VecDeque::from([seed]);
        let mut queued = vec![false; n];
        queued[seed] = true;
        while let Some(v) = queue.pop_front() {
            if weight >= half {
                break;
            }
            part[v] = 0;
            weight += g.vw[v];
            for &(w, _) in &g.adj[v] {
                if !queued[w] {
                    queued[w] = true;
                    queue.push_back(w);
                }
            }
        }
        refine(g, &mut part);
        let cut = cut_weight(g, &part);
        if best.as_ref().is_none_or(|(c, _)| cut < *c) {
            best = Some((cut, part));
        }
    }
    best.expect("a seed").1
}

fn cut_weight(g: &Graph, part: &[u8]) -> i64 {
    let mut cut = 0;
    for v in 0..g.n() {
        for &(w, e) in &g.adj[v] {
            if part[v] != part[w] {
                cut += e;
            }
        }
    }
    cut / 2
}

/// Fiduccia-Mattheyses refinement: in each pass, repeatedly move the unlocked boundary vertex of
/// greatest gain (cut reduction) that keeps the sides balanced, even when the gain is negative,
/// then roll back to the best state seen.
fn refine(g: &Graph, part: &mut [u8]) {
    let n = g.n();
    let total = g.total();
    let max_vertex = g.vw.iter().copied().max().unwrap_or(1);
    let limit = (total as f64 * 0.55).ceil() as i64 + max_vertex;
    let mut weights = [0i64; 2];
    for v in 0..n {
        weights[part[v] as usize] += g.vw[v];
    }
    for _pass in 0..12 {
        let mut gain = vec![0i64; n];
        let mut cut = 0i64;
        for v in 0..n {
            for &(w, e) in &g.adj[v] {
                if part[w] != part[v] {
                    gain[v] += e;
                    cut += e;
                } else {
                    gain[v] -= e;
                }
            }
        }
        cut /= 2;
        let is_boundary = |v: usize, part: &[u8]| g.adj[v].iter().any(|&(w, _)| part[w] != part[v]);
        let mut heap: BinaryHeap<(i64, Reverse<usize>)> = (0..n).filter(|&v| is_boundary(v, part)).map(|v| (gain[v], Reverse(v))).collect();
        let mut locked = vec![false; n];
        let mut moves: Vec<usize> = Vec::new();
        let start = (cut, (weights[0] - weights[1]).abs());
        let mut best = start;
        let mut best_len = 0;
        let mut since_best = 0;
        while let Some((gv, Reverse(v))) = heap.pop() {
            if locked[v] || gv != gain[v] {
                continue;
            }
            let from = part[v] as usize;
            if weights[1 - from] + g.vw[v] > limit {
                continue;
            }
            locked[v] = true;
            weights[from] -= g.vw[v];
            weights[1 - from] += g.vw[v];
            part[v] = 1 - from as u8;
            cut -= gv;
            gain[v] = -gv;
            for &(w, e) in &g.adj[v] {
                // After the move, an edge to a vertex now on the same side lowers its gain by 2e.
                if part[w] == part[v] {
                    gain[w] -= 2 * e;
                } else {
                    gain[w] += 2 * e;
                }
                if !locked[w] {
                    heap.push((gain[w], Reverse(w)));
                }
            }
            moves.push(v);
            let state = (cut, (weights[0] - weights[1]).abs());
            if state < best {
                best = state;
                best_len = moves.len();
                since_best = 0;
            } else {
                since_best += 1;
                if since_best > 200 {
                    break;
                }
            }
        }
        for &v in moves[best_len..].iter().rev() {
            let from = part[v] as usize;
            weights[from] -= g.vw[v];
            weights[1 - from] += g.vw[v];
            part[v] = 1 - from as u8;
        }
        if best_len == 0 {
            break;
        }
    }
}

/// A vertex separator from the edge cut: a minimum vertex cover of the bipartite graph of cut
/// edges, found from a maximum matching by König's theorem.
fn separator(g: &Graph, part: &[u8]) -> Vec<usize> {
    let n = g.n();
    let mut left: Vec<usize> = Vec::new();
    for v in 0..n {
        if part[v] == 0 && g.adj[v].iter().any(|&(w, _)| part[w] == 1) {
            left.push(v);
        }
    }
    let mut mate = vec![usize::MAX; n];
    // Maximum matching by augmenting paths found with breadth-first search.
    for &s in &left {
        let mut parent: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut queue = VecDeque::from([s]);
        let mut seen: HashSet<usize> = HashSet::from([s]);
        let mut found = None;
        'search: while let Some(u) = queue.pop_front() {
            for &(r, _) in &g.adj[u] {
                if part[r] != 1 || !seen.insert(r) {
                    continue;
                }
                parent.insert(r, u);
                if mate[r] == usize::MAX {
                    found = Some(r);
                    break 'search;
                }
                queue.push_back(mate[r]);
            }
        }
        if let Some(mut r) = found {
            loop {
                let u = parent[&r];
                let next = if u == s { usize::MAX } else { mate[u] };
                mate[r] = u;
                mate[u] = r;
                if next == usize::MAX {
                    break;
                }
                r = next;
            }
        }
    }
    // Vertices reachable from unmatched left vertices by alternating paths.
    let mut reach: HashSet<usize> = HashSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    for &s in &left {
        if mate[s] == usize::MAX {
            reach.insert(s);
            queue.push_back(s);
        }
    }
    while let Some(u) = queue.pop_front() {
        if part[u] == 0 {
            for &(r, _) in &g.adj[u] {
                if part[r] == 1 && mate[u] != r && reach.insert(r) {
                    queue.push_back(r);
                }
            }
        } else if mate[u] != usize::MAX && reach.insert(mate[u]) {
            queue.push_back(mate[u]);
        }
    }
    let mut sep: Vec<usize> = left.iter().copied().filter(|v| !reach.contains(v)).collect();
    for v in 0..n {
        if part[v] == 1 && reach.contains(&v) {
            sep.push(v);
        }
    }
    sep.sort_unstable();
    sep
}
