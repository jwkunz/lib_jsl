//! Convex hulls, Delaunay triangulations and Voronoi diagrams in any dimension, half-space
//! intersections and Voronoi diagrams on the sphere, following `scipy.spatial` (which wraps
//! Qhull): [`ConvexHullNd`], [`DelaunayNd`], [`VoronoiNd`], [`HalfspaceIntersection`] and
//! [`SphericalVoronoi`].
//!
//! Everything rests on one n-dimensional Quickhull (Barber, Dobkin and Huhdanpaa, 1996), the
//! algorithm inside Qhull: start from a simplex, and repeatedly take the point farthest outside
//! some facet, delete the facets it can see, and join it to the horizon. Delaunay triangulations
//! are lower hulls of the points lifted to the paraboloid `x_{d+1} = ‖x‖²`, Voronoi diagrams
//! their duals, and half-space intersections hulls of the dual points.
//!
//! See the book entry [Geometry in any dimension](https://jwkunz.github.io/lib_jsl/book/geometry/hulls-nd.html).

#![allow(clippy::needless_range_loop)]

use lib_jsl_core::ErrorsJSL;
use std::collections::HashMap;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// The determinant of a square matrix by Gaussian elimination with partial pivoting.
fn det(mut m: Vec<Vec<f64>>) -> f64 {
    let n = m.len();
    let mut d = 1.0;
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs())).unwrap();
        if m[p][k] == 0.0 {
            return 0.0;
        }
        if p != k {
            m.swap(p, k);
            d = -d;
        }
        d *= m[k][k];
        for i in k + 1..n {
            let f = m[i][k] / m[k][k];
            for j in k..n {
                m[i][j] -= f * m[k][j];
            }
        }
    }
    d
}

/// A unit vector orthogonal to the `d − 1` rows of `rows` (each of length `d`): the last column
/// of the Householder QR factor of `rowsᵀ`.
fn normal_of(rows: &[Vec<f64>], d: usize) -> Vec<f64> {
    let k = rows.len();
    // Columns of A = rowsᵀ (d × k); accumulate Householder reflectors H_j = I − 2 v vᵀ.
    let mut a: Vec<Vec<f64>> = rows.to_vec(); // a[j] is column j
    let mut vs: Vec<Vec<f64>> = Vec::new();
    for j in 0..k {
        let mut x = a[j].clone();
        for v in &vs {
            let c = 2.0 * dot(v, &x);
            x.iter_mut().zip(v).for_each(|(xi, vi)| *xi -= c * vi);
        }
        let tail_norm = x[j..].iter().map(|t| t * t).sum::<f64>().sqrt();
        let mut v = vec![0.0; d];
        if tail_norm > 0.0 {
            let alpha = if x[j] > 0.0 { -tail_norm } else { tail_norm };
            v[j..].copy_from_slice(&x[j..]);
            v[j] -= alpha;
            let vn = v.iter().map(|t| t * t).sum::<f64>().sqrt();
            if vn > 0.0 {
                v.iter_mut().for_each(|t| *t /= vn);
            }
        }
        vs.push(v);
        a[j] = x;
    }
    // Q e_d = H_0 H_1 … H_{k−1} e_d.
    let mut e = vec![0.0; d];
    e[d - 1] = 1.0;
    for v in vs.iter().rev() {
        let c = 2.0 * dot(v, &e);
        e.iter_mut().zip(v).for_each(|(ei, vi)| *ei -= c * vi);
    }
    e
}

/// One hull facet: `d` vertices, the outward unit normal `n` and offset `b` with
/// `n·x + b = 0` on the facet and `< 0` inside; `neighbors[i]` is the facet across the ridge
/// opposite `vertices[i]`.
#[derive(Clone, Debug)]
struct Facet {
    vertices: Vec<usize>,
    normal: Vec<f64>,
    offset: f64,
    neighbors: Vec<usize>,
    outside: Vec<usize>,
    alive: bool,
}

/// The raw Quickhull result: facets as vertex lists with their hyperplanes and neighbours, and the
/// interior point that orients them (a point that stays inside as the hull grows).
#[derive(Clone, Debug)]
struct Hull {
    facets: Vec<Facet>,
    interior: Vec<f64>,
}

fn make_facet(points: &[Vec<f64>], vertices: Vec<usize>, interior: &[f64]) -> Facet {
    let d = interior.len();
    let p0 = &points[vertices[0]];
    let rows: Vec<Vec<f64>> = vertices[1..].iter().map(|&v| sub(&points[v], p0)).collect();
    let mut normal = normal_of(&rows, d);
    let mut offset = -dot(&normal, p0);
    if dot(&normal, interior) + offset > 0.0 {
        normal.iter_mut().for_each(|t| *t = -*t);
        offset = -offset;
    }
    Facet { vertices, normal, offset, neighbors: Vec::new(), outside: Vec::new(), alive: true }
}

// ANCHOR: quickhull
/// Quickhull in `d ≥ 2` dimensions. `eps` is the distance below which a point counts as on a
/// facet; such points are not added (Qhull's default "coplanar points are inside").
fn quickhull(points: &[Vec<f64>], eps: f64) -> Result<Hull, ErrorsJSL> {
    let n = points.len();
    let d = points.first().map_or(0, |p| p.len());
    if d < 2 || n < d + 1 {
        return Err(ErrorsJSL::InvalidInputRange("Quickhull needs d ≥ 2 and at least d + 1 points"));
    }
    // Initial simplex: the extreme pair along the first coordinate, then repeatedly the point
    // farthest from the affine hull of those chosen (Gram-Schmidt on the differences).
    let lo = (0..n).min_by(|&a, &b| points[a][0].total_cmp(&points[b][0])).unwrap();
    let hi = (0..n).max_by(|&a, &b| points[a][0].total_cmp(&points[b][0])).unwrap();
    let mut simplex = vec![lo];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut candidate = Some(hi);
    while simplex.len() < d + 1 {
        let next = match candidate.take() {
            Some(c) if c != simplex[0] => c,
            _ => (0..n)
                .max_by(|&a, &b| {
                    let r = |i: usize| {
                        let mut v = sub(&points[i], &points[simplex[0]]);
                        for q in &basis {
                            let c = dot(q, &v);
                            v.iter_mut().zip(q).for_each(|(x, y)| *x -= c * y);
                        }
                        dot(&v, &v)
                    };
                    r(a).total_cmp(&r(b))
                })
                .unwrap(),
        };
        let mut v = sub(&points[next], &points[simplex[0]]);
        for q in &basis {
            let c = dot(q, &v);
            v.iter_mut().zip(q).for_each(|(x, y)| *x -= c * y);
        }
        let vn = dot(&v, &v).sqrt();
        if vn <= eps.max(f64::MIN_POSITIVE) {
            return Err(ErrorsJSL::InvalidInputRange("the points lie in a lower-dimensional subspace (the initial simplex is flat)"));
        }
        basis.push(v.iter().map(|t| t / vn).collect());
        simplex.push(next);
    }
    let interior: Vec<f64> = (0..d).map(|k| simplex.iter().map(|&i| points[i][k]).sum::<f64>() / (d + 1) as f64).collect();
    let mut facets: Vec<Facet> = (0..=d)
        .map(|skip| make_facet(points, simplex.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, &v)| v).collect(), &interior))
        .collect();
    // Facet i omits simplex vertex i; the facet across the ridge opposite vertex v of facet i is
    // the facet that omits v.
    for i in 0..=d {
        let verts = facets[i].vertices.clone();
        facets[i].neighbors = verts.iter().map(|v| simplex.iter().position(|s| s == v).unwrap()).collect();
    }
    let in_simplex: Vec<bool> = (0..n).map(|i| simplex.contains(&i)).collect();
    for p in 0..n {
        if in_simplex[p] {
            continue;
        }
        if let Some((f, _)) = facets.iter().enumerate().map(|(f, fa)| (f, dot(&fa.normal, &points[p]) + fa.offset)).filter(|(_, dist)| *dist > eps).max_by(|a, b| a.1.total_cmp(&b.1)) {
            facets[f].outside.push(p);
        }
    }
    let mut hull = Hull { facets, interior };
    expand(points, &mut hull, eps);
    Ok(hull)
}

/// Adds the points that lie outside facets (already assigned to their facet's `outside` list) to the
/// hull one at a time, the farthest of a facet first, until no facet has an outside point.
fn expand(points: &[Vec<f64>], hull: &mut Hull, eps: f64) {
    let d = hull.interior.len();
    let interior = hull.interior.clone();
    let facets = &mut hull.facets;
    while let Some(start) = facets.iter().position(|f| f.alive && !f.outside.is_empty()) {
        let fs = &facets[start];
        let apex = *fs.outside.iter().max_by(|&&a, &&b| (dot(&fs.normal, &points[a]) + fs.offset).total_cmp(&(dot(&fs.normal, &points[b]) + fs.offset))).unwrap();
        // Visible facets by a search over neighbours. A facet within `eps` of the apex's plane is not
        // visible, but facets that are nearly coplanar can leave a horizon that does not close up (a
        // sub-face of the horizon shared by one ridge or three). When that happens the facets a little
        // below the threshold are taken as visible too, in growing steps, until the horizon is closed.
        let mut visible = Vec::new();
        let mut seen: HashMap<usize, bool> = HashMap::new();
        for band in [0.0, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5] {
            let threshold = eps * (1.0 - band);
            visible = vec![start];
            seen = HashMap::from([(start, true)]);
            let mut k = 0;
            while k < visible.len() {
                let f = visible[k];
                k += 1;
                for &g in &facets[f].neighbors.clone() {
                    if g == usize::MAX || seen.contains_key(&g) {
                        continue;
                    }
                    let vis = dot(&facets[g].normal, &points[apex]) + facets[g].offset > threshold;
                    seen.insert(g, vis);
                    if vis {
                        visible.push(g);
                    }
                }
            }
            // The horizon closes up if every (d − 3)-face of it lies on exactly two horizon ridges.
            let mut count: HashMap<Vec<usize>, usize> = HashMap::new();
            for &f in &visible {
                for i in 0..d {
                    if seen.get(&facets[f].neighbors[i]).copied().unwrap_or(false) {
                        continue;
                    }
                    let verts: Vec<usize> = facets[f].vertices.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &v)| v).collect();
                    for skip in 0..verts.len() {
                        let mut key: Vec<usize> = verts.iter().enumerate().filter(|(j, _)| *j != skip).map(|(_, &v)| v).collect();
                        key.sort_unstable();
                        *count.entry(key).or_insert(0) += 1;
                    }
                }
            }
            if count.values().all(|&c| c == 2) {
                break;
            }
        }
        // Horizon ridges: (visible facet, index of the opposite vertex) with an invisible neighbour.
        let mut new_ids = Vec::new();
        let mut ridge_map: HashMap<Vec<usize>, (usize, usize)> = HashMap::new();
        for &f in &visible {
            for i in 0..d {
                let g = facets[f].neighbors[i];
                if seen.get(&g).copied().unwrap_or(false) {
                    continue;
                }
                let mut verts: Vec<usize> = facets[f].vertices.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &v)| v).collect();
                verts.push(apex);
                let mut nf = make_facet(points, verts, &interior);
                let id = facets.len();
                // Neighbour opposite the apex (the last vertex) is g; repoint g's link from f.
                nf.neighbors = vec![usize::MAX; d];
                nf.neighbors[d - 1] = g;
                if let Some(slot) = facets[g].neighbors.iter().position(|&h| h == f) {
                    facets[g].neighbors[slot] = id;
                }
                // Ridges through the apex, keyed by the sorted vertex set without one vertex.
                for j in 0..d - 1 {
                    let mut key: Vec<usize> = nf.vertices.iter().enumerate().filter(|(m, _)| *m != j).map(|(_, &v)| v).collect();
                    key.sort_unstable();
                    if let Some(&(other, oj)) = ridge_map.get(&key) {
                        nf.neighbors[j] = other;
                        facets[other].neighbors[oj] = id;
                    } else {
                        ridge_map.insert(key, (id, j));
                    }
                }
                facets.push(nf);
                new_ids.push(id);
            }
        }
        // Reassign the outside points of the deleted facets.
        let mut orphans = Vec::new();
        for &f in &visible {
            facets[f].alive = false;
            orphans.append(&mut facets[f].outside);
        }
        for p in orphans {
            if p == apex {
                continue;
            }
            if let Some((f, _)) = new_ids.iter().map(|&f| (f, dot(&facets[f].normal, &points[p]) + facets[f].offset)).filter(|(_, dist)| *dist > eps).max_by(|a, b| a.1.total_cmp(&b.1)) {
                facets[f].outside.push(p);
            }
        }
    }
}
// ANCHOR_END: quickhull

/// Drops the hull vertices that are not extreme. A point on an edge or in the relative interior of a
/// face of the hull can become a vertex of the simplicial facets (it was outside the hull while it was
/// still growing); Qhull's facet merging removes it. A vertex is extreme exactly when the normals of
/// the facets that meet there span `ℝᵈ` (otherwise they lie in the subspace orthogonal to the face the
/// point is inside). When some are not, the hull is built again on the extreme points alone.
fn drop_non_extreme(points: &[Vec<f64>], hull: Hull, eps: f64) -> Hull {
    let d = hull.interior.len();
    let n = points.len();
    let spread = (0..d).map(|k| points.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - points.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).fold(0.0f64, f64::max);
    let tol = (5.0 * eps / spread.max(f64::MIN_POSITIVE)).max(1e-14);
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, f) in hull.facets.iter().enumerate().filter(|(_, f)| f.alive) {
        for &v in &f.vertices {
            incident[v].push(i);
        }
    }
    let mut keep = vec![false; n];
    let mut all = true;
    for v in 0..n {
        if incident[v].is_empty() {
            continue;
        }
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for &fi in &incident[v] {
            let mut x = hull.facets[fi].normal.clone();
            for q in &basis {
                let c = dot(q, &x);
                x.iter_mut().zip(q).for_each(|(a, b)| *a -= c * b);
            }
            let nn = dot(&x, &x).sqrt();
            if nn > tol {
                basis.push(x.iter().map(|t| t / nn).collect());
                if basis.len() == d {
                    break;
                }
            }
        }
        keep[v] = basis.len() == d;
        all &= keep[v];
    }
    if all || keep.iter().filter(|&&k| k).count() <= d {
        return hull;
    }
    let ids: Vec<usize> = (0..n).filter(|&v| keep[v]).collect();
    let sub_points: Vec<Vec<f64>> = ids.iter().map(|&v| points[v].clone()).collect();
    match quickhull(&sub_points, eps) {
        Ok(mut h) => {
            for f in h.facets.iter_mut() {
                f.vertices.iter_mut().for_each(|v| *v = ids[*v]);
            }
            h
        }
        Err(_) => hull,
    }
}

/// A tolerance for "on the facet" from the size of the coordinates (Qhull's is similar).
fn default_eps(points: &[Vec<f64>]) -> f64 {
    let d = points.first().map_or(1, |p| p.len());
    let m = points.iter().flat_map(|p| p.iter()).fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    let spread = (0..d).map(|k| points.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - points.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).fold(0.0f64, f64::max);
    10.0 * (d as f64) * f64::EPSILON * m.max(spread)
}

fn factorial(k: usize) -> f64 {
    (1..=k).map(|i| i as f64).product()
}

/// The `(d − 1)`-volume of a simplex with `d` vertices in `ℝ^d`, from the Gram determinant.
fn facet_area(points: &[Vec<f64>], verts: &[usize]) -> f64 {
    let p0 = &points[verts[0]];
    let e: Vec<Vec<f64>> = verts[1..].iter().map(|&v| sub(&points[v], p0)).collect();
    let g: Vec<Vec<f64>> = e.iter().map(|a| e.iter().map(|b| dot(a, b)).collect()).collect();
    det(g).max(0.0).sqrt() / factorial(e.len())
}

/// Options in the spirit of Qhull's `qhull_options` string (SciPy's `qhull_options` argument),
/// for the subset that this implementation can honour. [`QhullOptions::parse`] reads a string:
///
/// - `Qt` (triangulated output), `Qbb` (scale the lifted coordinate), `Qz` (a point at infinity),
///   `Qc` and `Pp` are always on or without effect here, and are accepted;
/// - `QJ` or `QJn` joggles the input: every coordinate is moved by a deterministic pseudo-random
///   amount of up to `n` times the extent of the point set (default 3e-12), which makes
///   degenerate input (cospherical points, coplanar facets) simplicial at the price of a result
///   for the moved points;
/// - `En` sets the distance below which a point counts as on a facet (absolute, as Qhull's
///   `E` roundoff error), replacing the default derived from the coordinates.
///
/// Any other option is an error, so that nothing is silently ignored.
#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
pub struct QhullOptions {
    /// Joggle size relative to the extent of the points (`QJ`).
    pub joggle: Option<f64>,
    /// The coplanarity tolerance (`E`).
    pub tolerance: Option<f64>,
}

impl QhullOptions {
    /// Parses a Qhull option string such as `"Qt QJ1e-9 E1e-12"` (whitespace-separated; the empty
    /// string gives the defaults).
    pub fn parse(options: &str) -> Result<QhullOptions, ErrorsJSL> {
        let mut out = QhullOptions::default();
        for token in options.split_whitespace() {
            match token {
                "Qt" | "Qbb" | "Qz" | "Qc" | "Pp" | "Qx" => {}
                "QJ" => out.joggle = Some(3e-12),
                t if t.starts_with("QJ") => out.joggle = Some(t[2..].parse().map_err(|_| ErrorsJSL::InvalidInputRange("QJ needs a number, as in QJ1e-9"))?),
                t if t.starts_with('E') && t.len() > 1 => out.tolerance = Some(t[1..].parse().map_err(|_| ErrorsJSL::InvalidInputRange("E needs a number, as in E1e-12"))?),
                _ => return Err(ErrorsJSL::InvalidInputRange("unsupported Qhull option (supported: Qt, Qbb, Qz, Qc, Pp, Qx, QJ[n], E<n>)")),
            }
        }
        Ok(out)
    }

    /// The points moved by the joggle, if there is one.
    fn joggled(&self, points: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let Some(size) = self.joggle else { return points.to_vec() };
        let d = points.first().map_or(0, |p| p.len());
        let extent = (0..d).map(|k| points.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - points.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).fold(0.0f64, f64::max).max(f64::MIN_POSITIVE);
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        points
            .iter()
            .map(|p| {
                p.iter()
                    .map(|&x| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        x + ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * size * extent
                    })
                    .collect()
            })
            .collect()
    }
}

// ANCHOR: convex_hull_nd
/// The convex hull of points in any dimension `d ≥ 2` (SciPy's `ConvexHull`), with simplicial
/// facets. Points within a small tolerance of a facet are treated as inside.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ConvexHullNd {
    pub points: Vec<Vec<f64>>,
    /// Each facet as `d` point indices (SciPy's `simplices`).
    pub simplices: Vec<Vec<usize>>,
    /// Each facet's hyperplane `[n, b]` with outward unit normal `n` and `n·x + b ≤ 0` inside
    /// (SciPy's `equations`).
    pub equations: Vec<Vec<f64>>,
    /// For each facet, the facets across the ridges opposite each of its vertices.
    pub neighbors: Vec<Vec<usize>>,
    /// The hull's vertices, sorted (SciPy's `vertices` is in counter-clockwise order in 2-D).
    pub vertices: Vec<usize>,
    /// The hull's facets as Qhull sees them after merging: for each facet of the polytope (all the
    /// coplanar pieces of a cube's face, say), the indices into `simplices` of the simplices that
    /// triangulate it. A facet that is already a simplex has one entry.
    pub facet_groups: Vec<Vec<usize>>,
    /// The `d`-volume enclosed and the `(d − 1)`-volume of the boundary.
    pub volume: f64,
    pub area: f64,
    /// The Quickhull state, kept so that points can be added without starting over.
    hull: Hull,
    eps: f64,
    /// The points the hull was computed from (the joggled ones, with `QJ`).
    work: Vec<Vec<f64>>,
    options: QhullOptions,
}

impl ConvexHullNd {
    pub fn new(points: &[Vec<f64>]) -> Result<ConvexHullNd, ErrorsJSL> {
        Self::with_options(points, &QhullOptions::default())
    }

    /// As [`ConvexHullNd::new`] with Qhull-style options (see [`QhullOptions`]).
    pub fn with_options(points: &[Vec<f64>], options: &QhullOptions) -> Result<ConvexHullNd, ErrorsJSL> {
        let d = points.first().map_or(0, |p| p.len());
        if points.iter().any(|p| p.len() != d || p.iter().any(|v| !v.is_finite())) {
            return Err(ErrorsJSL::InvalidInputRange("points must be finite and of one dimension"));
        }
        let work = options.joggled(points);
        let eps = options.tolerance.unwrap_or_else(|| default_eps(&work));
        let hull = drop_non_extreme(&work, quickhull(&work, eps)?, eps);
        Ok(Self::from_hull(points.to_vec(), work, hull, eps, options.clone()))
    }

    fn from_hull(points: Vec<Vec<f64>>, work: Vec<Vec<f64>>, hull: Hull, eps: f64, options: QhullOptions) -> ConvexHullNd {
        let d = hull.interior.len();
        let alive: Vec<usize> = (0..hull.facets.len()).filter(|&i| hull.facets[i].alive).collect();
        let index: HashMap<usize, usize> = alive.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // Facets that lie in one hyperplane (the pieces of a cube's face, a lattice's cell) are one facet of the
        // polytope: group them, and triangulate each group by a rule that depends only on its vertices.
        let mut parent: Vec<usize> = (0..alive.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (k, &i) in alive.iter().enumerate() {
            for &g in &hull.facets[i].neighbors {
                let kg = index[&g];
                if kg > k {
                    let mut union: Vec<usize> = hull.facets[i].vertices.iter().chain(&hull.facets[g].vertices).copied().collect();
                    union.sort_unstable();
                    union.dedup();
                    if affine_rank(&work, &union, eps) < d {
                        let (a, b) = (find(&mut parent, k), find(&mut parent, kg));
                        parent[a] = b;
                    }
                }
            }
        }
        let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
        for k in 0..alive.len() {
            let r = find(&mut parent, k);
            members.entry(r).or_default().push(k);
        }
        let mut roots: Vec<usize> = members.keys().copied().collect();
        roots.sort_unstable();
        let mut simplices: Vec<Vec<usize>> = Vec::new();
        let mut equations: Vec<Vec<f64>> = Vec::new();
        let mut facet_groups: Vec<Vec<usize>> = Vec::new();
        let equation = |i: usize| -> Vec<f64> {
            let mut e = hull.facets[i].normal.clone();
            e.push(hull.facets[i].offset);
            e
        };
        for r in roots {
            let group = &members[&r];
            let first = group[0];
            if group.len() == 1 {
                facet_groups.push(vec![simplices.len()]);
                simplices.push(hull.facets[alive[first]].vertices.clone());
                equations.push(equation(alive[first]));
                continue;
            }
            // The boundary of the merged facet: the ridges that belong to one piece only.
            let mut count: HashMap<Vec<usize>, (usize, Vec<usize>)> = HashMap::new();
            for &k in group {
                let v = &hull.facets[alive[k]].vertices;
                for skip in 0..d {
                    let ridge: Vec<usize> = v.iter().enumerate().filter(|(j, _)| *j != skip).map(|(_, &x)| x).collect();
                    let mut key = ridge.clone();
                    key.sort_unstable();
                    count.entry(key).or_insert((0, ridge)).0 += 1;
                }
            }
            let mut rim: Vec<Vec<usize>> = count.into_values().filter(|(c, _)| *c == 1).map(|(_, f)| f).collect();
            rim.sort_unstable();
            let mut tri = pulling_triangulation(&work, rim, eps);
            if tri.is_empty() || tri.iter().any(|t| t.len() != d) {
                // Numerical trouble: keep the pieces as the hull built them.
                tri = group.iter().map(|&k| hull.facets[alive[k]].vertices.clone()).collect();
            }
            for t in tri.iter_mut() {
                t.sort_unstable();
            }
            tri.sort_unstable();
            let eq = equation(alive[first]);
            let mut ids = Vec::new();
            for t in tri {
                ids.push(simplices.len());
                simplices.push(t);
                equations.push(eq.clone());
            }
            facet_groups.push(ids);
        }
        // Neighbours across ridges, from the simplices themselves.
        let mut by_ridge: HashMap<Vec<usize>, Vec<(usize, usize)>> = HashMap::new();
        for (si, sv) in simplices.iter().enumerate() {
            for skip in 0..d {
                let mut key: Vec<usize> = sv.iter().enumerate().filter(|(j, _)| *j != skip).map(|(_, &x)| x).collect();
                key.sort_unstable();
                by_ridge.entry(key).or_default().push((si, skip));
            }
        }
        let mut neighbors: Vec<Vec<usize>> = vec![vec![usize::MAX; d]; simplices.len()];
        for sharing in by_ridge.values() {
            if let [(a, ja), (b, jb)] = sharing[..] {
                neighbors[a][ja] = b;
                neighbors[b][jb] = a;
            }
        }
        let mut vertices: Vec<usize> = simplices.iter().flatten().copied().collect();
        vertices.sort_unstable();
        vertices.dedup();
        // Volume from a cone over each facet with apex at the vertex centroid.
        let c: Vec<f64> = (0..d).map(|k| vertices.iter().map(|&v| work[v][k]).sum::<f64>() / vertices.len() as f64).collect();
        let mut volume = 0.0;
        let mut area = 0.0;
        for (s, e) in simplices.iter().zip(&equations) {
            let a = facet_area(&work, s);
            area += a;
            volume += a * (-(dot(&e[..d], &c) + e[d])) / d as f64;
        }
        ConvexHullNd { points, simplices, equations, neighbors, vertices, facet_groups, volume, area, hull, eps, work, options }
    }

    /// Adds points (SciPy's `add_points`): the new points get the next indices. The hull is grown
    /// from its current state, as Quickhull does: only the new points that lie outside it are
    /// added, each replacing the facets it sees, and nothing is recomputed for the rest. The hull
    /// is that of the union (the order of the simplices may differ from a fresh computation).
    pub fn add_points(&mut self, new: &[Vec<f64>]) -> Result<(), ErrorsJSL> {
        let d = self.hull.interior.len();
        if new.iter().any(|p| p.len() != d || p.iter().any(|v| !v.is_finite())) {
            return Err(ErrorsJSL::InvalidInputRange("points must be finite and of the hull's dimension"));
        }
        if new.is_empty() {
            return Ok(());
        }
        let first = self.points.len();
        let mut points = std::mem::take(&mut self.points);
        points.extend_from_slice(new);
        // The joggle of the old points is kept; the new points are joggled the same way.
        let mut work = std::mem::take(&mut self.work);
        let moved = if self.options.joggle.is_some() { self.options.joggled(&points)[first..].to_vec() } else { new.to_vec() };
        work.extend(moved);
        let eps = self.eps.max(if self.options.tolerance.is_some() { 0.0 } else { default_eps(&work) });
        let mut hull = std::mem::replace(&mut self.hull, Hull { facets: Vec::new(), interior: Vec::new() });
        for p in first..work.len() {
            let best = hull
                .facets
                .iter()
                .enumerate()
                .filter(|(_, f)| f.alive)
                .map(|(i, f)| (i, dot(&f.normal, &work[p]) + f.offset))
                .filter(|(_, dist)| *dist > eps)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((f, _)) = best {
                hull.facets[f].outside.push(p);
            }
        }
        expand(&work, &mut hull, eps);
        let hull = drop_non_extreme(&work, hull, eps);
        *self = Self::from_hull(points, work, hull, eps, self.options.clone());
        Ok(())
    }
}
// ANCHOR_END: convex_hull_nd

// ANCHOR: delaunay_nd
/// The Delaunay triangulation of points in any dimension `d ≥ 2` (SciPy's `Delaunay`): the
/// lower facets of the hull of the points lifted to `(x, ‖x‖²)`. Degenerate (cospherical) sets,
/// such as grids, are triangulated by a tiny deterministic perturbation of the lifted
/// coordinate, which picks one of their valid triangulations (Qhull's "joggle").
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DelaunayNd {
    pub points: Vec<Vec<f64>>,
    /// Each simplex as `d + 1` point indices.
    pub simplices: Vec<Vec<usize>>,
    /// `neighbors[s][i]`: the simplex opposite vertex `i` of simplex `s`, or `None` on the hull.
    pub neighbors: Vec<Vec<Option<usize>>>,
    /// For each simplex, the barycentric transform: rows `0..d` hold `T⁻¹` and row `d` the
    /// vertex `r = x_{v_d}`, so that `c = T⁻¹ (x − r)` gives the first `d` barycentric
    /// coordinates (SciPy's `transform`).
    pub transform: Vec<Vec<Vec<f64>>>,
    /// Whether this is the furthest-site triangulation.
    pub furthest_site: bool,
    /// The lifted hull, kept so that points can be added without starting over.
    state: DelState,
}

/// The lifted hull behind a [`DelaunayNd`]: the points in the frame fixed at construction (lifted
/// to the paraboloid, then the point at infinity, then any added points), the Quickhull state,
/// and what is needed to lift the points that are added later in the same way.
#[derive(Clone, Debug)]
struct DelState {
    /// The lifted points; index `top` is the point at infinity.
    lifted: Vec<Vec<f64>>,
    top: usize,
    hull: Hull,
    lo: Vec<f64>,
    scale: f64,
    /// The state of the generator of the lifting joggle.
    jog: u64,
    eps: f64,
    options: QhullOptions,
}

fn invert(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    let mut a: Vec<Vec<f64>> = m.iter().enumerate().map(|(i, r)| {
        let mut r = r.clone();
        r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
        r
    }).collect();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-300 {
            return None;
        }
        a.swap(k, p);
        let piv = a[k][k];
        a[k].iter_mut().for_each(|v| *v /= piv);
        for i in 0..n {
            if i != k {
                let f = a[i][k];
                if f != 0.0 {
                    let rk = a[k].clone();
                    a[i].iter_mut().zip(&rk).for_each(|(x, y)| *x -= f * y);
                }
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

/// The rank of the vectors `p − p₀` for `p` in `vs` (the affine dimension of the points), to tolerance `tol`.
fn affine_rank(points: &[Vec<f64>], vs: &[usize], tol: f64) -> usize {
    let p0 = &points[vs[0]];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for &v in &vs[1..] {
        let mut x = sub(&points[v], p0);
        for q in &basis {
            let c = dot(q, &x);
            x.iter_mut().zip(q).for_each(|(a, b)| *a -= c * b);
        }
        let n = dot(&x, &x).sqrt();
        if n > tol {
            basis.push(x.iter().map(|t| t / n).collect());
        }
    }
    basis.len()
}

/// The pulling triangulation of a convex polytope given by the simplices of its boundary: every facet
/// of the polytope that does not contain the polytope's lexicographically smallest vertex (the apex) is
/// itself triangulated the same way (from its own boundary) and coned to the apex. The result depends
/// only on the vertices, not on how the boundary was triangulated. `boundary` holds `k` vertices per
/// simplex; the triangulation has `k + 1`.
fn pulling_triangulation(points: &[Vec<f64>], boundary: Vec<Vec<usize>>, tol: f64) -> Vec<Vec<usize>> {
    let Some(first) = boundary.first() else { return Vec::new() };
    let k = first.len();
    let m = boundary.len();
    // Facets of the polytope: boundary simplices that share a ridge and lie in one flat of dimension k − 1.
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut by_ridge: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
    for (si, s) in boundary.iter().enumerate() {
        for skip in 0..k {
            let mut key: Vec<usize> = s.iter().enumerate().filter(|(j, _)| *j != skip).map(|(_, &v)| v).collect();
            key.sort_unstable();
            by_ridge.entry(key).or_default().push(si);
        }
    }
    for sharing in by_ridge.values() {
        if let [a, b] = sharing[..] {
            let mut union: Vec<usize> = boundary[a].iter().chain(&boundary[b]).copied().collect();
            union.sort_unstable();
            union.dedup();
            if affine_rank(points, &union, tol) < k {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
    }
    let mut facets: HashMap<usize, Vec<usize>> = HashMap::new();
    for si in 0..m {
        let r = find(&mut parent, si);
        facets.entry(r).or_default().push(si);
    }
    let mut all: Vec<usize> = boundary.iter().flatten().copied().collect();
    all.sort_unstable();
    all.dedup();
    let apex = *all.iter().min_by(|&&a, &&b| points[a].iter().zip(&points[b]).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))).expect("a polytope has vertices");
    let mut roots: Vec<usize> = facets.keys().copied().collect();
    roots.sort_unstable();
    let mut out = Vec::new();
    for r in roots {
        let simplices: Vec<&Vec<usize>> = facets[&r].iter().map(|&i| &boundary[i]).collect();
        if simplices.iter().any(|s| s.contains(&apex)) {
            continue;
        }
        // The facet's own triangulation: a single simplex stays, a merged facet is pulled from its boundary.
        let triangulation: Vec<Vec<usize>> = if simplices.len() == 1 || k < 3 {
            simplices.iter().map(|s| (*s).clone()).collect()
        } else {
            let mut count: HashMap<Vec<usize>, (usize, Vec<usize>)> = HashMap::new();
            for s in &simplices {
                for skip in 0..k {
                    let face: Vec<usize> = s.iter().enumerate().filter(|(j, _)| *j != skip).map(|(_, &v)| v).collect();
                    let mut key = face.clone();
                    key.sort_unstable();
                    let e = count.entry(key).or_insert((0, face));
                    e.0 += 1;
                }
            }
            let mut rim: Vec<Vec<usize>> = count.into_values().filter(|(c, _)| *c == 1).map(|(_, f)| f).collect();
            rim.sort_unstable();
            pulling_triangulation(points, rim, tol)
        };
        out.extend(triangulation.into_iter().map(|mut t| {
            t.push(apex);
            t
        }));
    }
    out
}

/// The triangulation with its ties resolved by a rule that depends only on the points: facets of the
/// (joggled) lifted hull that lie in one hyperplane of the *unjoggled* lifted points (four or more
/// cospherical points: a grid cell, a regular polytope) are merged into one cell, and the cell is
/// triangulated by a fan from its lexicographically smallest vertex (Qhull's `Qt` fans from an apex
/// too, but chooses it by internal numbering). The result does not depend on the order of the points or
/// on the joggle, so a triangulation grown by `add_points` equals a fresh one on degenerate sets. A cell
/// whose fan does not tile it (numerical trouble) keeps the joggled triangulation.
fn canonical_ties(points: &[Vec<f64>], lo: &[f64], scale: f64, vertices: Vec<Vec<usize>>, neighbors: Vec<Vec<Option<usize>>>) -> (Vec<Vec<usize>>, Vec<Vec<Option<usize>>>) {
    let d = lo.len();
    let n = vertices.len();
    if n == 0 {
        return (vertices, neighbors);
    }
    // Distances are compared with this fraction of the extent of the points.
    let tol = 1e-9 * scale;
    let lift = |v: usize| -> Vec<f64> {
        let mut q: Vec<f64> = points[v].iter().zip(lo).map(|(x, l)| (x - l) / scale).collect();
        let r2: f64 = q.iter().map(|t| t * t).sum();
        q.push(r2);
        q
    };
    // The unjoggled hyperplane of every facet.
    let planes: Vec<(Vec<f64>, f64)> = vertices
        .iter()
        .map(|vs| {
            let p0 = lift(vs[0]);
            let rows: Vec<Vec<f64>> = vs[1..].iter().map(|&v| sub(&lift(v), &p0)).collect();
            let normal = normal_of(&rows, d + 1);
            let offset = -dot(&normal, &p0);
            (normal, offset)
        })
        .collect();
    let volume = |vs: &[usize]| -> f64 { det((1..=d).map(|k| sub(&points[vs[k]], &points[vs[0]])).collect()).abs() / factorial(d) };
    // A facet of the joggled hull can be flat in the plane of the points (its vertices dependent); its lifted
    // hyperplane is then arbitrary, so it is joined to its neighbours by the plane of the other one.
    let vols: Vec<f64> = vertices.iter().map(|vs| volume(vs)).collect();
    let vmax = vols.iter().cloned().fold(0.0f64, f64::max);
    let flat: Vec<bool> = vols.iter().map(|&v| v <= 1e-12 * vmax).collect();
    // Union-find over neighbouring facets whose opposite vertices lie on the plane.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for f in 0..n {
        for (i, g) in neighbors[f].iter().enumerate() {
            let Some(g) = *g else { continue };
            // The vertex of g that is not on the ridge shared with f (the ridge omits f's vertex i).
            let opposite = vertices[g].iter().find(|v| !vertices[f].iter().enumerate().any(|(j, w)| j != i && w == *v)).copied();
            let Some(o) = opposite else { continue };
            let on_plane = if !flat[f] {
                (dot(&planes[f].0, &lift(o)) + planes[f].1).abs() < 1e-9
            } else if !flat[g] {
                (dot(&planes[g].0, &lift(vertices[f][i])) + planes[g].1).abs() < 1e-9
            } else {
                // Two flat facets: they share a cell if the plane of either one's other neighbours is
                // unknowable here; join them (a flat pair never separates two cells).
                true
            };
            if on_plane {
                let (a, b) = (find(&mut parent, f), find(&mut parent, g));
                parent[a] = b;
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for f in 0..n {
        let r = find(&mut parent, f);
        groups.entry(r).or_default().push(f);
    }
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut roots: Vec<usize> = groups.keys().copied().collect();
    roots.sort_unstable();
    for r in roots {
        let members = &groups[&r];
        if members.len() == 1 {
            // A flat facet with no neighbour at all is an artefact of the joggle: it covers no volume and nothing
            // can be reached through it.
            if !(flat[members[0]] && neighbors[members[0]].iter().all(|g| g.is_none())) {
                out.push(vertices[members[0]].clone());
            }
            continue;
        }
        let in_group: std::collections::HashSet<usize> = members.iter().copied().collect();
        let mut cell: Vec<usize> = members.iter().flat_map(|&f| vertices[f].iter().copied()).collect();
        cell.sort_unstable();
        cell.dedup();
        let apex = *cell.iter().min_by(|&&a, &&b| points[a].iter().zip(&points[b]).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))).expect("a cell has vertices");
        // The cell's boundary: the ridges of its facets that no other facet of the cell shares.
        let mut boundary: Vec<Vec<usize>> = Vec::new();
        for &f in members {
            for (i, g) in neighbors[f].iter().enumerate() {
                if g.is_some_and(|g| in_group.contains(&g)) {
                    continue;
                }
                boundary.push(vertices[f].iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &v)| v).collect());
            }
        }
        let _ = apex;
        // The joggled triangulation of the cell's boundary can contain flat simplices (four corners of a
        // square as a "tetrahedron"), which the pulling rule cannot place: a cell of cospherical points is
        // the convex hull of its vertices, so take its boundary from the hull, which merges and
        // triangulates the coplanar pieces itself.
        if let Ok(hull) = ConvexHullNd::new(&cell.iter().map(|&v| points[v].clone()).collect::<Vec<_>>()) {
            boundary = hull.simplices.iter().map(|s| s.iter().map(|&i| cell[i]).collect()).collect();
        }
        let fan = pulling_triangulation(points, boundary, tol);
        let want: f64 = members.iter().map(|&f| volume(&vertices[f])).sum();
        let got: f64 = fan.iter().map(|s| volume(s)).sum();
        if (got - want).abs() <= 1e-9 * want.max(f64::MIN_POSITIVE) {
            // The fan's flat simplices (ridges in a face through the apex) carry no volume: drop them.
            out.extend(fan.into_iter().filter(|s| volume(s) > 1e-12 * want / members.len() as f64));
        } else {
            out.extend(members.iter().map(|&f| vertices[f].clone()));
        }
    }
    // Neighbours from the shared ridges.
    let mut ridges: HashMap<Vec<usize>, Vec<(usize, usize)>> = HashMap::new();
    for (s, vs) in out.iter().enumerate() {
        for i in 0..vs.len() {
            let mut key: Vec<usize> = vs.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &v)| v).collect();
            key.sort_unstable();
            ridges.entry(key).or_default().push((s, i));
        }
    }
    let mut nb: Vec<Vec<Option<usize>>> = out.iter().map(|vs| vec![None; vs.len()]).collect();
    for shared in ridges.values() {
        if let [(a, i), (b, j)] = shared[..] {
            nb[a][i] = Some(b);
            nb[b][j] = Some(a);
        }
    }
    (out, nb)
}

/// A point in the frame of the triangulation (the unit box of the construction), lifted to the
/// paraboloid with the tiny joggle of the lifted coordinate.
fn lift_point(p: &[f64], lo: &[f64], scale: f64, jog: &mut u64) -> Vec<f64> {
    let mut q: Vec<f64> = p.iter().zip(lo).map(|(x, l)| (x - l) / scale).collect();
    *jog ^= *jog << 13;
    *jog ^= *jog >> 7;
    *jog ^= *jog << 17;
    let j = ((*jog >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e-11;
    let r2: f64 = q.iter().map(|v| v * v).sum();
    q.push(r2 + j);
    q
}

impl DelaunayNd {
    pub fn new(points: &[Vec<f64>]) -> Result<DelaunayNd, ErrorsJSL> {
        Self::build(points, false, &QhullOptions::default())
    }

    /// As [`DelaunayNd::new`] with Qhull-style options (see [`QhullOptions`]): `QJ` moves the
    /// points by a larger amount than the built-in tiny joggle, and `E` sets the tolerance of the
    /// lifted hull.
    pub fn with_options(points: &[Vec<f64>], options: &QhullOptions) -> Result<DelaunayNd, ErrorsJSL> {
        Self::build(points, false, options)
    }

    /// The furthest-site Delaunay triangulation (SciPy's `Delaunay(furthest_site=True)`): the
    /// simplices whose circumscribed sphere contains *all* the points, from the upper facets of
    /// the lifted hull. It triangulates the convex hull of the points, using only the points that
    /// are vertices of the hull; the others appear in no simplex.
    pub fn new_furthest_site(points: &[Vec<f64>]) -> Result<DelaunayNd, ErrorsJSL> {
        Self::build(points, true, &QhullOptions::default())
    }

    /// The furthest-site triangulation with Qhull-style options.
    pub fn new_furthest_site_with_options(points: &[Vec<f64>], options: &QhullOptions) -> Result<DelaunayNd, ErrorsJSL> {
        Self::build(points, true, options)
    }

    /// Adds points (SciPy's `add_points`): the new points get the next indices. They are lifted in
    /// the frame (the box and the joggle sequence) fixed when the triangulation was made and added to
    /// the lifted hull as Quickhull does, so the old points are not touched: only the facets that a
    /// new point sees are replaced. In general position the result is the triangulation of a fresh
    /// computation; for cospherical sets it is one of the valid ones, which may differ from a fresh
    /// computation's, since the joggle depends on the order in which the points arrive.
    pub fn add_points(&mut self, new: &[Vec<f64>]) -> Result<(), ErrorsJSL> {
        let d = self.state.lo.len();
        if new.iter().any(|p| p.len() != d || p.iter().any(|v| !v.is_finite())) {
            return Err(ErrorsJSL::InvalidInputRange("points must be finite and of the triangulation's dimension"));
        }
        if new.is_empty() {
            return Ok(());
        }
        let first = self.points.len();
        let mut points = std::mem::take(&mut self.points);
        points.extend_from_slice(new);
        let mut state = std::mem::replace(&mut self.state, DelState { lifted: Vec::new(), top: 0, hull: Hull { facets: Vec::new(), interior: Vec::new() }, lo: Vec::new(), scale: 1.0, jog: 0, eps: 0.0, options: QhullOptions::default() });
        let moved: Vec<Vec<f64>> = if state.options.joggle.is_some() { state.options.joggled(&points)[first..].to_vec() } else { new.to_vec() };
        let first_new = state.lifted.len();
        for p in &moved {
            let q = lift_point(p, &state.lo, state.scale, &mut state.jog);
            state.lifted.push(q);
        }
        for h in first_new..state.lifted.len() {
            let best = state
                .hull
                .facets
                .iter()
                .enumerate()
                .filter(|(_, f)| f.alive)
                .map(|(i, f)| (i, dot(&f.normal, &state.lifted[h]) + f.offset))
                .filter(|(_, dist)| *dist > state.eps)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((f, _)) = best {
                state.hull.facets[f].outside.push(h);
            }
        }
        expand(&state.lifted, &mut state.hull, state.eps);
        *self = Self::from_state(points, self.furthest_site, state);
        Ok(())
    }

    fn build(points: &[Vec<f64>], furthest_site: bool, options: &QhullOptions) -> Result<DelaunayNd, ErrorsJSL> {
        let d = points.first().map_or(0, |p| p.len());
        if d < 1 || points.iter().any(|p| p.len() != d || p.iter().any(|v| !v.is_finite())) {
            return Err(ErrorsJSL::InvalidInputRange("points must be finite and of one dimension"));
        }
        // Scale to a unit box (Qhull's Qbb) and lift, with a tiny deterministic joggle (and the
        // larger one that `QJ` asks for).
        let moved = options.joggled(points);
        let lo: Vec<f64> = (0..d).map(|k| moved.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).collect();
        let hi: Vec<f64> = (0..d).map(|k| moved.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max)).collect();
        let scale = (0..d).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max).max(f64::MIN_POSITIVE);
        let mut jog = 0x9E3779B97F4A7C15u64;
        let mut lifted: Vec<Vec<f64>> = moved.iter().map(|p| lift_point(p, &lo, scale, &mut jog)).collect();
        // A point far above the paraboloid closes the hull (Qhull's Qz) and keeps upper facets
        // separate from lower ones; for the furthest-site triangulation it is a point far below,
        // and the upper facets are the ones kept.
        let top = lifted.len();
        let mut far: Vec<f64> = vec![0.5; d];
        far.push(if furthest_site { -1e3 * (d as f64 + 1.0) } else { 1e3 * (d as f64 + 1.0) });
        lifted.push(far);
        let eps = options.tolerance.unwrap_or(1e2 * (d as f64 + 1.0) * f64::EPSILON * 4.0);
        let hull = quickhull(&lifted, eps)?;
        Ok(Self::from_state(points.to_vec(), furthest_site, DelState { lifted, top, hull, lo, scale, jog, eps, options: options.clone() }))
    }

    /// The triangulation from the lifted hull: its lower (or, furthest-site, upper) facets that do not
    /// touch the point at infinity, with the hull's point indices translated to the input's.
    fn from_state(points: Vec<Vec<f64>>, furthest_site: bool, state: DelState) -> DelaunayNd {
        let d = state.lo.len();
        let top = state.top;
        let hull = &state.hull;
        let wanted = |nz: f64| if furthest_site { nz > 1e-6 } else { nz < -1e-6 };
        let alive: Vec<usize> = (0..hull.facets.len()).filter(|&i| hull.facets[i].alive && wanted(hull.facets[i].normal[d]) && !hull.facets[i].vertices.contains(&top)).collect();
        let index: HashMap<usize, usize> = alive.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // Hull indices above the point at infinity are the added points, one place later than the input's.
        let input = |h: usize| if h > top { h - 1 } else { h };
        let facet_vertices: Vec<Vec<usize>> = alive.iter().map(|&i| hull.facets[i].vertices.iter().map(|&h| input(h)).collect()).collect();
        let facet_neighbors: Vec<Vec<Option<usize>>> = alive.iter().map(|&i| hull.facets[i].neighbors.iter().map(|g| index.get(g).copied()).collect()).collect();
        let (simplices, neighbors) = canonical_ties(&points, &state.lo, state.scale, facet_vertices, facet_neighbors);
        let transform = simplices
            .iter()
            .map(|s| {
                let r = &points[s[d]];
                let t: Vec<Vec<f64>> = (0..d).map(|row| (0..d).map(|col| points[s[col]][row] - r[row]).collect()).collect();
                let mut out = invert(&t).unwrap_or_else(|| vec![vec![f64::NAN; d]; d]);
                out.push(r.clone());
                out
            })
            .collect();
        DelaunayNd { points, simplices, neighbors, transform, furthest_site, state }
    }

    /// The barycentric coordinates of `x` in simplex `s` (`d + 1` values summing to 1).
    pub fn barycentric(&self, s: usize, x: &[f64]) -> Vec<f64> {
        let t = &self.transform[s];
        let d = x.len();
        let dx = sub(x, &t[d]);
        let mut c: Vec<f64> = (0..d).map(|i| dot(&t[i], &dx)).collect();
        let last = 1.0 - c.iter().sum::<f64>();
        c.push(last);
        c
    }

    /// The simplex containing `x`, or `None` outside the triangulation (SciPy's `find_simplex`),
    /// by a walk from simplex 0 towards `x`, falling back to a full search.
    pub fn find_simplex(&self, x: &[f64]) -> Option<usize> {
        let tol = 1e2 * f64::EPSILON;
        if self.simplices.is_empty() {
            return None;
        }
        let mut s = 0;
        for _ in 0..4 * self.simplices.len() + 10 {
            let c = self.barycentric(s, x);
            let (i, m) = c.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).map(|(i, m)| (i, *m)).unwrap();
            if m >= -tol {
                return Some(s);
            }
            match self.neighbors[s][i] {
                Some(t) => s = t,
                None => break,
            }
        }
        (0..self.simplices.len()).find(|&s| self.barycentric(s, x).iter().all(|&c| c >= -tol))
    }
}
// ANCHOR_END: delaunay_nd

/// The circumcentre of a simplex with `d + 1` vertices in `ℝ^d`.
fn circumcenter(pts: &[&Vec<f64>]) -> Option<Vec<f64>> {
    let d = pts[0].len();
    let p0 = pts[0];
    let a: Vec<Vec<f64>> = pts[1..].iter().map(|p| sub(p, p0).iter().map(|v| 2.0 * v).collect()).collect();
    let b: Vec<f64> = pts[1..].iter().map(|p| dot(p, p) - dot(p0, p0)).collect();
    let inv = invert(&a)?;
    Some((0..d).map(|i| dot(&inv[i], &b)).collect())
}

// ANCHOR: voronoi_nd
/// The Voronoi diagram of points in any dimension (SciPy's `Voronoi`), as the dual of the
/// Delaunay triangulation: one Voronoi vertex per Delaunay simplex (its circumcentre), one
/// region per input point, and one ridge per Delaunay edge (pair of neighbouring points).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VoronoiNd {
    pub points: Vec<Vec<f64>>,
    pub vertices: Vec<Vec<f64>>,
    /// The pairs of input points that each ridge separates.
    pub ridge_points: Vec<[usize; 2]>,
    /// The Voronoi vertices of each ridge, with `None` for a vertex at infinity (SciPy's −1).
    pub ridge_vertices: Vec<Vec<Option<usize>>>,
    /// For each input point, the vertices of its region (unordered), with `None` if unbounded.
    pub regions: Vec<Vec<Option<usize>>>,
    /// Whether this is the furthest-site diagram.
    pub furthest_site: bool,
}

impl VoronoiNd {
    pub fn new(points: &[Vec<f64>]) -> Result<VoronoiNd, ErrorsJSL> {
        Self::build(points, false, &QhullOptions::default())
    }

    /// The furthest-site Voronoi diagram (SciPy's `Voronoi(furthest_site=True)`): the dual of the
    /// furthest-site Delaunay triangulation, whose cells are the points of the plane (or space) for
    /// which a given input point is the *farthest*. Only the vertices of the convex hull have a
    /// region, and every region is unbounded; the other points get empty regions.
    pub fn new_furthest_site(points: &[Vec<f64>]) -> Result<VoronoiNd, ErrorsJSL> {
        Self::build(points, true, &QhullOptions::default())
    }

    /// As [`VoronoiNd::new`] or [`VoronoiNd::new_furthest_site`] with Qhull-style options.
    pub fn with_options(points: &[Vec<f64>], furthest_site: bool, options: &QhullOptions) -> Result<VoronoiNd, ErrorsJSL> {
        Self::build(points, furthest_site, options)
    }

    fn build(points: &[Vec<f64>], furthest_site: bool, options: &QhullOptions) -> Result<VoronoiNd, ErrorsJSL> {
        let tri = if furthest_site { DelaunayNd::new_furthest_site_with_options(points, options)? } else { DelaunayNd::with_options(points, options)? };
        let vertices: Vec<Vec<f64>> = tri.simplices.iter().map(|s| circumcenter(&s.iter().map(|&i| &points[i]).collect::<Vec<_>>()).unwrap_or_else(|| vec![f64::NAN; points[0].len()])).collect();
        // Ridges: point pairs sharing a Delaunay edge, with the simplices around that edge.
        let mut ridges: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
        let mut on_hull: HashMap<[usize; 2], bool> = HashMap::new();
        for (si, s) in tri.simplices.iter().enumerate() {
            for a in 0..s.len() {
                for b in a + 1..s.len() {
                    let key = [s[a].min(s[b]), s[a].max(s[b])];
                    ridges.entry(key).or_default().push(si);
                    // The edge is on the hull if some facet opposite another vertex is.
                    let hull_edge = (0..s.len()).any(|k| k != a && k != b && tri.neighbors[si][k].is_none());
                    *on_hull.entry(key).or_insert(false) |= hull_edge;
                }
            }
        }
        let mut keys: Vec<[usize; 2]> = ridges.keys().copied().collect();
        keys.sort_unstable();
        let mut ridge_points = Vec::new();
        let mut ridge_vertices = Vec::new();
        let mut regions: Vec<Vec<Option<usize>>> = vec![Vec::new(); points.len()];
        for key in keys {
            // In 3-D and above an edge in a single simplex gives a degenerate ridge with one
            // finite vertex, which Qhull (and so SciPy) leaves out.
            if points[0].len() >= 3 && ridges[&key].len() < 2 {
                continue;
            }
            let mut vs: Vec<Option<usize>> = ridges[&key].iter().map(|&s| Some(s)).collect();
            if on_hull[&key] {
                vs.insert(0, None);
            }
            for &p in &key {
                for v in &vs {
                    if !regions[p].contains(v) {
                        regions[p].push(*v);
                    }
                }
            }
            ridge_points.push(key);
            ridge_vertices.push(vs);
        }
        Ok(VoronoiNd { points: points.to_vec(), vertices, ridge_points, ridge_vertices, regions, furthest_site })
    }
}
// ANCHOR_END: voronoi_nd

// ANCHOR: halfspace
/// The intersection of half-spaces `A x + b ≤ 0` (SciPy's `HalfspaceIntersection`), given a
/// point strictly inside all of them: each half-space maps to the dual point
/// `aᵢ / −(aᵢ·c + bᵢ)` (relative to the interior point `c`), each facet of the dual points'
/// convex hull to a vertex of the intersection.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HalfspaceIntersection {
    /// The vertices of the intersection, one per dual facet (SciPy's `intersections`).
    pub intersections: Vec<Vec<f64>>,
    /// For each vertex, the half-spaces whose boundaries meet there (SciPy's `dual_facets`).
    pub dual_facets: Vec<Vec<usize>>,
    /// The dual points' hull vertices: the half-spaces that are not redundant.
    pub dual_vertices: Vec<usize>,
}

impl HalfspaceIntersection {
    /// `halfspaces` rows are `[a, b]` (length `d + 1`).
    pub fn new(halfspaces: &[Vec<f64>], interior_point: &[f64]) -> Result<HalfspaceIntersection, ErrorsJSL> {
        let d = interior_point.len();
        if halfspaces.iter().any(|h| h.len() != d + 1) {
            return Err(ErrorsJSL::InvalidInputRange("each half-space is [a, b] with a of the point's dimension"));
        }
        let duals: Vec<Vec<f64>> = halfspaces
            .iter()
            .map(|h| {
                let s = -(dot(&h[..d], interior_point) + h[d]);
                h[..d].iter().map(|a| a / s).collect()
            })
            .collect();
        if halfspaces.iter().any(|h| dot(&h[..d], interior_point) + h[d] >= 0.0) {
            return Err(ErrorsJSL::InvalidInputRange("the interior point must lie strictly inside every half-space"));
        }
        let hull = ConvexHullNd::new(&duals)?;
        let intersections = hull.equations.iter().map(|e| (0..d).map(|k| -e[k] / e[d] + interior_point[k]).collect()).collect();
        Ok(HalfspaceIntersection { intersections, dual_facets: hull.simplices.clone(), dual_vertices: hull.vertices })
    }
}
// ANCHOR_END: halfspace

// ANCHOR: spherical_voronoi
/// The Voronoi diagram of points on a sphere in `ℝ³` (SciPy's `SphericalVoronoi`): the convex
/// hull of the points is their Delaunay triangulation on the sphere, and each triangle's
/// circumcentre projected onto the sphere (its outward normal times the radius) is a Voronoi
/// vertex. Regions are sorted counter-clockwise seen from outside.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SphericalVoronoi {
    pub vertices: Vec<[f64; 3]>,
    pub regions: Vec<Vec<usize>>,
    pub radius: f64,
    pub center: [f64; 3],
}

impl SphericalVoronoi {
    pub fn new(points: &[[f64; 3]], radius: f64, center: [f64; 3]) -> Result<SphericalVoronoi, ErrorsJSL> {
        if points.len() < 4 || radius.is_nan() || radius <= 0.0 {
            return Err(ErrorsJSL::InvalidInputRange("need at least 4 points and a positive radius"));
        }
        let rel: Vec<Vec<f64>> = points.iter().map(|p| (0..3).map(|k| p[k] - center[k]).collect()).collect();
        if rel.iter().any(|p| ((dot(p, p)).sqrt() - radius).abs() > 1e-8 * radius.max(1.0)) {
            return Err(ErrorsJSL::InvalidInputRange("the points must lie on the sphere"));
        }
        let hull = ConvexHullNd::new(&rel)?;
        if hull.vertices.len() != points.len() {
            return Err(ErrorsJSL::InvalidInputRange("duplicate points"));
        }
        let vertices: Vec<[f64; 3]> = hull.equations.iter().map(|e| [e[0] * radius + center[0], e[1] * radius + center[1], e[2] * radius + center[2]]).collect();
        let mut regions: Vec<Vec<usize>> = vec![Vec::new(); points.len()];
        for (f, s) in hull.simplices.iter().enumerate() {
            for &p in s {
                regions[p].push(f);
            }
        }
        // Sort each region's vertices by angle around the generator.
        for (p, reg) in regions.iter_mut().enumerate() {
            let n: Vec<f64> = rel[p].iter().map(|v| v / radius).collect();
            let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = {
                let c = dot(&helper, &n);
                let u: Vec<f64> = (0..3).map(|k| helper[k] - c * n[k]).collect();
                let un = dot(&u, &u).sqrt();
                u.iter().map(|x| x / un).collect::<Vec<_>>()
            };
            let w = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
            reg.sort_by(|&a, &b| {
                let ang = |v: usize| {
                    let q: Vec<f64> = (0..3).map(|k| vertices[v][k] - center[k]).collect();
                    dot(&q, &w).atan2(dot(&q, &u))
                };
                ang(a).total_cmp(&ang(b))
            });
        }
        Ok(SphericalVoronoi { vertices, regions, radius, center })
    }

    /// The area of each region on the sphere (SciPy's `calculate_areas`), from the spherical
    /// excess of the triangles fanned from the generator.
    pub fn calculate_areas(&self, points: &[[f64; 3]]) -> Vec<f64> {
        let r = self.radius;
        self.regions
            .iter()
            .zip(points)
            .map(|(reg, p)| {
                let unit = |q: &[f64; 3]| {
                    let v: Vec<f64> = (0..3).map(|k| q[k] - self.center[k]).collect();
                    let n = dot(&v, &v).sqrt();
                    v.iter().map(|x| x / n).collect::<Vec<f64>>()
                };
                let g = unit(p);
                let k = reg.len();
                (0..k)
                    .map(|i| {
                        let a = unit(&self.vertices[reg[i]]);
                        let b = unit(&self.vertices[reg[(i + 1) % k]]);
                        // Van Oosterom and Strackee: tan(E/2) = |g·(a×b)| / (1 + g·a + a·b + b·g).
                        let cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                        let num = dot(&g, &cross).abs();
                        let den = 1.0 + dot(&g, &a) + dot(&a, &b) + dot(&b, &g);
                        2.0 * num.atan2(den)
                    })
                    .sum::<f64>()
                    * r
                    * r
            })
            .collect()
    }
}
// ANCHOR_END: spherical_voronoi

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (s >> 11) as f64 / (1u64 << 53) as f64
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn hull_of_a_cube_and_random_points() {
        // The unit cube with interior points: 8 vertices, 12 triangles, volume 1, area 6.
        let mut pts: Vec<Vec<f64>> = (0..8).map(|i| vec![(i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2 & 1) as f64]).collect();
        pts.extend(lcg(50, 3, 1).into_iter().map(|p| p.iter().map(|v| 0.1 + 0.8 * v).collect()));
        let h = ConvexHullNd::new(&pts).unwrap();
        assert_eq!(h.vertices, (0..8).collect::<Vec<_>>());
        assert!((h.volume - 1.0).abs() < 1e-12 && (h.area - 6.0).abs() < 1e-12, "{} {}", h.volume, h.area);
        // 4-D: every random point is inside or on the hull, and Euler's relation for the
        // simplicial boundary (each ridge in two facets).
        let pts = lcg(60, 4, 2);
        let h = ConvexHullNd::new(&pts).unwrap();
        assert!(pts.iter().all(|p| h.equations.iter().all(|e| dot(&e[..4], p) + e[4] <= 1e-10)));
        assert!(h.neighbors.iter().enumerate().all(|(f, ns)| ns.iter().all(|&g| h.neighbors[g].contains(&f))));
    }

    #[test]
    fn delaunay_is_empty_sphere_and_covers_the_hull() {
        for d in [2usize, 3] {
            let pts = lcg(40, d, 3 + d as u64);
            let t = DelaunayNd::new(&pts).unwrap();
            // Empty circumspheres.
            for s in &t.simplices {
                let c = circumcenter(&s.iter().map(|&i| &pts[i]).collect::<Vec<_>>()).unwrap();
                let r2 = dot(&sub(&pts[s[0]], &c), &sub(&pts[s[0]], &c));
                assert!(pts.iter().all(|p| dot(&sub(p, &c), &sub(p, &c)) >= r2 * (1.0 - 1e-9)));
            }
            // Volumes add up to the hull's.
            let vol: f64 = t.simplices.iter().map(|s| det((1..=d).map(|k| sub(&pts[s[k]], &pts[s[0]])).collect()).abs() / factorial(d)).sum();
            assert!((vol - ConvexHullNd::new(&pts).unwrap().volume).abs() < 1e-12, "{d}");
            let x: Vec<f64> = vec![0.5; d];
            let s = t.find_simplex(&x).unwrap();
            assert!(t.barycentric(s, &x).iter().all(|c| *c >= -1e-12));
        }
        // A grid (cospherical quadruples) still triangulates.
        let grid: Vec<Vec<f64>> = (0..16).map(|i| vec![(i % 4) as f64, (i / 4) as f64]).collect();
        let t = DelaunayNd::new(&grid).unwrap();
        assert_eq!(t.simplices.len(), 18);
    }

    #[test]
    fn furthest_site_spheres_contain_every_point_and_cover_the_hull() {
        for d in [2usize, 3] {
            let pts = lcg(30, d, 11 + d as u64);
            let t = DelaunayNd::new_furthest_site(&pts).unwrap();
            assert!(t.furthest_site && !t.simplices.is_empty());
            let hull = ConvexHullNd::new(&pts).unwrap();
            for s in &t.simplices {
                // Only hull vertices take part, and every point lies inside the circumsphere.
                assert!(s.iter().all(|v| hull.vertices.contains(v)));
                let c = circumcenter(&s.iter().map(|&i| &pts[i]).collect::<Vec<_>>()).unwrap();
                let r2 = dot(&sub(&pts[s[0]], &c), &sub(&pts[s[0]], &c));
                assert!(pts.iter().all(|p| dot(&sub(p, &c), &sub(p, &c)) <= r2 * (1.0 + 1e-9)), "d = {d}");
            }
            // The simplices tile the convex hull of the points.
            let vol: f64 = t.simplices.iter().map(|s| det((1..=d).map(|k| sub(&pts[s[k]], &pts[s[0]])).collect()).abs() / factorial(d)).sum();
            assert!((vol - hull.volume).abs() < 1e-10, "{d}: {vol} against {}", hull.volume);
        }
    }

    #[test]
    fn add_points_equals_a_fresh_computation() {
        let pts = lcg(30, 3, 5);
        let more = lcg(10, 3, 6);
        let mut h = ConvexHullNd::new(&pts).unwrap();
        h.add_points(&more).unwrap();
        let all: Vec<Vec<f64>> = pts.iter().chain(&more).cloned().collect();
        let fresh = ConvexHullNd::new(&all).unwrap();
        assert_eq!((h.vertices.clone(), h.simplices.len()), (fresh.vertices.clone(), fresh.simplices.len()));
        assert!((h.volume - fresh.volume).abs() < 1e-14);
        let mut t = DelaunayNd::new_furthest_site(&pts).unwrap();
        t.add_points(&more).unwrap();
        assert!(t.furthest_site && t.points.len() == 40);
        assert_eq!(t.simplices.len(), DelaunayNd::new_furthest_site(&all).unwrap().simplices.len());
    }

    #[test]
    fn halfspaces_of_a_square_and_a_spherical_voronoi() {
        // |x| ≤ 1, |y| ≤ 1 plus a redundant x + y ≤ 5.
        let hs = vec![vec![1.0, 0.0, -1.0], vec![-1.0, 0.0, -1.0], vec![0.0, 1.0, -1.0], vec![0.0, -1.0, -1.0], vec![1.0, 1.0, -5.0]];
        let h = HalfspaceIntersection::new(&hs, &[0.1, -0.2]).unwrap();
        let mut v: Vec<(i64, i64)> = h.intersections.iter().map(|p| ((p[0] * 1e9).round() as i64, (p[1] * 1e9).round() as i64)).collect();
        v.sort_unstable();
        assert_eq!(v, vec![(-1_000_000_000, -1_000_000_000), (-1_000_000_000, 1_000_000_000), (1_000_000_000, -1_000_000_000), (1_000_000_000, 1_000_000_000)]);
        assert_eq!(h.dual_vertices, vec![0, 1, 2, 3]);
        // The octahedron's vertices on the unit sphere: the Voronoi regions are the 8 octants'
        // cube corners, each region of area 4π/6.
        let pts = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let sv = SphericalVoronoi::new(&pts, 1.0, [0.0; 3]).unwrap();
        assert_eq!(sv.vertices.len(), 8);
        let s3 = 1.0 / 3f64.sqrt();
        assert!(sv.vertices.iter().all(|v| v.iter().all(|c| (c.abs() - s3).abs() < 1e-12)));
        assert!(sv.calculate_areas(&pts).iter().all(|a| (a - 4.0 * std::f64::consts::PI / 6.0).abs() < 1e-12));
    }

    #[test]
    fn furthest_site_voronoi_matches_scipy() {
        // SciPy 1.17: Voronoi(default_rng(3).random((9, 2)), furthest_site=True).
        let pts: Vec<Vec<f64>> = [
            [0.08564916714362436, 0.2368105065960997],
            [0.8012744652063969, 0.5821620360643678],
            [0.09412864224039919, 0.4331269402364738],
            [0.479051298140834, 0.15973891463707857],
            [0.7345771514092145, 0.11367201992140341],
            [0.39122819049566204, 0.5167401826213637],
            [0.4306280204141778, 0.5867985714381407],
            [0.7378377872921602, 0.9562672548360985],
            [0.28420116374879145, 0.648547207079825],
        ]
        .iter()
        .map(|p| p.to_vec())
        .collect();
        let v = VoronoiNd::new_furthest_site(&pts).unwrap();
        assert!(v.furthest_site);
        let mut verts: Vec<(i64, i64)> = v.vertices.iter().map(|p| ((p[0] * 1e8).round() as i64, (p[1] * 1e8).round() as i64)).collect();
        verts.sort_unstable();
        let want: [(f64, f64); 5] = [(-0.5817794072, 0.5400699217), (0.4785632495, 0.535966657), (0.7308321403, 0.3072845296), (1.4327916019, -0.5564564445), (4.489001782, 21.6705920953)];
        let mut want: Vec<(i64, i64)> = want.iter().map(|p| ((p.0 * 1e8).round() as i64, (p.1 * 1e8).round() as i64)).collect();
        want.sort_unstable();
        assert_eq!(verts.len(), 5);
        for (a, b) in verts.iter().zip(&want) {
            assert!((a.0 - b.0).abs() < 200 && (a.1 - b.1).abs() < 2000, "{a:?} {b:?}");
        }
        let mut rp: Vec<[usize; 2]> = v.ridge_points.clone();
        rp.sort_unstable();
        assert_eq!(rp, vec![[0, 2], [0, 3], [0, 4], [0, 7], [1, 4], [1, 7], [2, 7], [2, 8], [3, 4], [4, 7], [7, 8]]);
        // Only the hull vertices have regions, and all of them are unbounded.
        let with_region: Vec<usize> = (0..pts.len()).filter(|&i| !v.regions[i].is_empty()).collect();
        assert_eq!(with_region, vec![0, 1, 2, 3, 4, 7, 8]);
        assert!(with_region.iter().all(|&i| v.regions[i].contains(&None)));
    }

    #[test]
    fn adding_points_grows_the_hull_in_place() {
        for d in [2usize, 3, 4] {
            let all = lcg(60, d, 21 + d as u64);
            let mut h = ConvexHullNd::new(&all[..20]).unwrap();
            // One batch, then single points; each state equals a fresh hull of the same points.
            h.add_points(&all[20..35]).unwrap();
            let fresh = ConvexHullNd::new(&all[..35]).unwrap();
            assert_eq!(h.vertices, fresh.vertices, "d = {d}");
            assert!((h.volume - fresh.volume).abs() < 1e-12 * (1.0 + fresh.volume) && (h.area - fresh.area).abs() < 1e-12 * (1.0 + fresh.area));
            for k in 35..60 {
                h.add_points(&all[k..k + 1]).unwrap();
            }
            let fresh = ConvexHullNd::new(&all).unwrap();
            assert_eq!(h.vertices, fresh.vertices);
            assert_eq!(h.simplices.len(), fresh.simplices.len());
            assert!((h.volume - fresh.volume).abs() < 1e-12 * (1.0 + fresh.volume));
            // Interior points change nothing.
            let centre: Vec<f64> = (0..d).map(|k| all.iter().map(|p| p[k]).sum::<f64>() / all.len() as f64).collect();
            let before = h.simplices.len();
            h.add_points(&[centre]).unwrap();
            assert_eq!(h.simplices.len(), before);
            assert_eq!(h.points.len(), 61);
        }
    }

    #[test]
    fn qhull_options_are_parsed_and_joggle_makes_flat_input_valid() {
        let o = QhullOptions::parse("Qt Qbb Qc QJ1e-9 E1e-12").unwrap();
        assert_eq!((o.joggle, o.tolerance), (Some(1e-9), Some(1e-12)));
        assert_eq!(QhullOptions::parse("QJ").unwrap().joggle, Some(3e-12));
        assert_eq!(QhullOptions::parse("").unwrap(), QhullOptions::default());
        assert!(QhullOptions::parse("Qs").is_err() && QhullOptions::parse("QJx").is_err());
        // Points on a line: no hull without a joggle, a sliver with one (as in Qhull).
        let line: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64, 2.0 * i as f64]).collect();
        assert!(ConvexHullNd::new(&line).is_err());
        let h = ConvexHullNd::with_options(&line, &QhullOptions::parse("QJ1e-6").unwrap()).unwrap();
        assert!(h.volume > 0.0 && h.volume < 1e-3, "{}", h.volume);
        assert_eq!(h.points, line);
        // A grid is cospherical: a joggled Delaunay is a valid triangulation of the square.
        let grid: Vec<Vec<f64>> = (0..4).flat_map(|i| (0..4).map(move |j| vec![i as f64, j as f64])).collect();
        let t = DelaunayNd::with_options(&grid, &QhullOptions::parse("QJ1e-8").unwrap()).unwrap();
        let area: f64 = t.simplices.iter().map(|s| det((1..=2).map(|k| sub(&grid[s[k]], &grid[s[0]])).collect()).abs() / 2.0).sum();
        assert!((area - 9.0).abs() < 1e-6, "{area}");
    }

    fn simplex_set(t: &DelaunayNd) -> Vec<Vec<usize>> {
        let mut v: Vec<Vec<usize>> = t.simplices.iter().map(|s| { let mut s = s.clone(); s.sort_unstable(); s }).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn delaunay_add_points_is_incremental_and_equals_a_fresh_triangulation() {
        for d in [2usize, 3, 4] {
            let all = lcg(50, d, 31 + d as u64);
            let mut t = DelaunayNd::new(&all[..18]).unwrap();
            t.add_points(&all[18..30]).unwrap();
            // Points in general position: the same simplices as a fresh triangulation of those points.
            assert_eq!(simplex_set(&t), simplex_set(&DelaunayNd::new(&all[..30]).unwrap()), "d = {d}");
            for k in 30..50 {
                t.add_points(&all[k..k + 1]).unwrap();
            }
            let fresh = DelaunayNd::new(&all).unwrap();
            assert_eq!(simplex_set(&t), simplex_set(&fresh), "d = {d}");
            assert_eq!(t.points.len(), 50);
            // The empty-sphere property and the neighbour structure hold for every simplex.
            for s in &t.simplices {
                let c = circumcenter(&s.iter().map(|&i| &all[i]).collect::<Vec<_>>()).unwrap();
                let r2 = dot(&sub(&all[s[0]], &c), &sub(&all[s[0]], &c));
                assert!(all.iter().all(|p| dot(&sub(p, &c), &sub(p, &c)) >= r2 * (1.0 - 1e-9)));
            }
            assert_eq!(t.neighbors.len(), t.simplices.len());
            // find_simplex works on the grown triangulation.
            let centre: Vec<f64> = (0..d).map(|k| all.iter().map(|p| p[k]).sum::<f64>() / 50.0).collect();
            assert!(t.find_simplex(&centre).is_some());
        }
        // A grid in two halves: a valid triangulation of the whole square (it may differ from a fresh one).
        let grid: Vec<Vec<f64>> = (0..5).flat_map(|i| (0..5).map(move |j| vec![i as f64, j as f64])).collect();
        let mut t = DelaunayNd::new(&grid[..13]).unwrap();
        t.add_points(&grid[13..]).unwrap();
        let area: f64 = t.simplices.iter().map(|s| det((1..=2).map(|k| sub(&grid[s[k]], &grid[s[0]])).collect()).abs() / 2.0).sum();
        assert!((area - 16.0).abs() < 1e-6, "{area}");
        // The furthest-site triangulation grows too, and a point outside the old box is fine.
        let pts = lcg(25, 2, 77);
        let mut f = DelaunayNd::new_furthest_site(&pts[..15]).unwrap();
        f.add_points(&pts[15..]).unwrap();
        assert_eq!(simplex_set(&f), simplex_set(&DelaunayNd::new_furthest_site(&pts).unwrap()));
        let mut g = DelaunayNd::new(&pts).unwrap();
        g.add_points(&[vec![5.0, 5.0], vec![-4.0, 3.0]]).unwrap();
        assert!(g.find_simplex(&[0.0, 3.0]).is_some() && g.find_simplex(&[0.0, 4.5]).is_none() && g.points.len() == 27);
    }

    /// The simplices of a triangulation as sets of coordinates (so that two orderings of the same
    /// points can be compared).
    fn geometric_simplices(t: &DelaunayNd) -> Vec<Vec<Vec<i64>>> {
        let mut v: Vec<Vec<Vec<i64>>> = t
            .simplices
            .iter()
            .map(|s| {
                let mut c: Vec<Vec<i64>> = s.iter().map(|&i| t.points[i].iter().map(|x| (x * 1e6).round() as i64).collect()).collect();
                c.sort();
                c
            })
            .collect();
        v.sort();
        v
    }

    #[test]
    fn cospherical_ties_are_resolved_by_a_rule_that_depends_only_on_the_points() {
        // A 5 × 5 grid in any order, and built in two steps, gives one triangulation: fans from the
        // lowest corner of every cell, so all the diagonals run the same way.
        let grid: Vec<Vec<f64>> = (0..5).flat_map(|i| (0..5).map(move |j| vec![i as f64, j as f64])).collect();
        let fresh = DelaunayNd::new(&grid).unwrap();
        assert_eq!(fresh.simplices.len(), 32);
        let area: f64 = fresh.simplices.iter().map(|s| det((1..=2).map(|k| sub(&grid[s[k]], &grid[s[0]])).collect()).abs() / 2.0).sum();
        assert!((area - 16.0).abs() < 1e-9);
        let mut shuffled = grid.clone();
        let mut state = 7u64;
        for k in (1..shuffled.len()).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            shuffled.swap(k, (state >> 33) as usize % (k + 1));
        }
        assert_eq!(geometric_simplices(&DelaunayNd::new(&shuffled).unwrap()), geometric_simplices(&fresh));
        let mut grown = DelaunayNd::new(&grid[..9]).unwrap();
        grown.add_points(&grid[9..]).unwrap();
        assert_eq!(geometric_simplices(&grown), geometric_simplices(&fresh));
        // Neighbours are consistent: a shared ridge is listed on both sides.
        for (s, nb) in fresh.neighbors.iter().enumerate() {
            for (i, g) in nb.iter().enumerate() {
                if let Some(g) = g {
                    let shared: Vec<usize> = fresh.simplices[s].iter().enumerate().filter(|(j, _)| *j != i).map(|(_, &v)| v).collect();
                    assert!(shared.iter().all(|v| fresh.simplices[*g].contains(v)) && fresh.neighbors[*g].contains(&Some(s)));
                }
            }
        }
        // The cube: eight cospherical points, one cell, still a tiling of volume 1 in any order.
        let cube: Vec<Vec<f64>> = (0..8).map(|m| (0..3).map(|k| ((m >> k) & 1) as f64).collect()).collect();
        let t = DelaunayNd::new(&cube).unwrap();
        let vol: f64 = t.simplices.iter().map(|s| det((1..=3).map(|k| sub(&cube[s[k]], &cube[s[0]])).collect()).abs() / 6.0).sum();
        assert!((vol - 1.0).abs() < 1e-9, "{vol}");
        let reversed: Vec<Vec<f64>> = cube.iter().rev().cloned().collect();
        assert_eq!(geometric_simplices(&DelaunayNd::new(&reversed).unwrap()), geometric_simplices(&t));
        // A 4 × 4 × 4 grid in 3-D tiles the cube.
        let g3: Vec<Vec<f64>> = (0..4).flat_map(|i| (0..4).flat_map(move |j| (0..4).map(move |k| vec![i as f64, j as f64, k as f64]))).collect();
        let t3 = DelaunayNd::new(&g3).unwrap();
        let vol3: f64 = t3.simplices.iter().map(|s| det((1..=3).map(|k| sub(&g3[s[k]], &g3[s[0]])).collect()).abs() / 6.0).sum();
        assert!((vol3 - 27.0).abs() < 1e-8, "{vol3}");
    }
}
