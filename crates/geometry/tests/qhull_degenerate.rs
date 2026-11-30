#![allow(clippy::needless_range_loop)]
//! Degenerate and nearly coplanar point sets against SciPy (Qhull): lattices, a cube's surface and
//! edges, a point set on a sphere, two nearly parallel planes. Reference values (vertex count,
//! volume, area) come from `scipy.spatial.ConvexHull` (`data/qhull_degenerate.txt`).
use lib_jsl_geometry::algorithms::hull_nd::ConvexHullNd;

#[test]
fn degenerate_inputs_have_qhulls_vertices_volume_and_area() {
    let text = include_str!("data/qhull_degenerate.txt");
    let mut lines = text.lines();
    let mut checked = 0;
    while let Some(h) = lines.next() {
        let f: Vec<&str> = h.split_whitespace().collect();
        let (name, n, nv, vol, area) = (f[1], f[3].parse::<usize>().unwrap(), f[4].parse::<usize>().unwrap(), f[5].parse::<f64>().unwrap(), f[6].parse::<f64>().unwrap());
        let pts: Vec<Vec<f64>> = (0..n).map(|_| lines.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
        let hull = ConvexHullNd::new(&pts).unwrap();
        // Two planes 1e-13 apart in their noise: Qhull merges differently at the noise level.
        let slack = if name == "slab_3d" { 2 } else { 0 };
        assert!(hull.vertices.len().abs_diff(nv) <= slack, "{name}: {} vertices, SciPy {nv}", hull.vertices.len());
        assert!((hull.volume - vol).abs() <= 1e-9 * vol.max(1.0), "{name}: volume {} vs {vol}", hull.volume);
        assert!((hull.area - area).abs() <= 1e-9 * area.max(1.0), "{name}: area {} vs {area}", hull.area);
        // SciPy's number of distinct facet hyperplanes, and its number of simplices where `Qt` produces no
        // zero-volume ones (in 3-D, and for sets in general position, where the hull is simplicial).
        let facets = [("lattice3_2", 4), ("lattice3_3", 6), ("lattice3_4", 8), ("cube_surface_5", 6), ("cube_edges", 6), ("cube_5", 10), ("sphere_2", 40), ("sphere_3", 76), ("sphere_4", 194), ("simplex_points", 4), ("random_6", 1797)];
        if let Some((_, want)) = facets.iter().find(|(nm, _)| *nm == name) {
            assert_eq!(hull.facet_groups.len(), *want, "{name}: facets");
        }
        let simplices = [("lattice3_2", 4), ("lattice3_3", 12), ("cube_surface_5", 12), ("cube_edges", 12), ("sphere_2", 40), ("sphere_3", 76), ("sphere_4", 194), ("simplex_points", 4), ("random_6", 1797)];
        if let Some((_, want)) = simplices.iter().find(|(nm, _)| *nm == name) {
            assert_eq!(hull.simplices.len(), *want, "{name}: simplices");
        }
        checked += 1;
    }
    assert_eq!(checked, 13);
}

#[test]
fn points_on_edges_and_faces_are_not_vertices_and_stay_so_when_added() {
    // Corners of the unit square with an extra point on each edge and one in the middle.
    let mut pts = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![1.0, 1.0], vec![0.0, 1.0]];
    let mut hull = ConvexHullNd::new(&pts).unwrap();
    hull.add_points(&[vec![0.5, 0.0], vec![1.0, 0.5], vec![0.5, 0.5]]).unwrap();
    pts.extend([vec![0.5, 0.0], vec![1.0, 0.5], vec![0.5, 0.5]]);
    assert_eq!(hull.vertices, vec![0, 1, 2, 3]);
    assert!((hull.area - 4.0).abs() < 1e-12 && (hull.volume - 1.0).abs() < 1e-12);
    let fresh = ConvexHullNd::new(&pts).unwrap();
    assert_eq!(fresh.vertices, vec![0, 1, 2, 3]);
}

fn cube(d: usize) -> Vec<Vec<f64>> {
    (0..1usize << d).map(|c| (0..d).map(|k| (c >> k & 1) as f64).collect()).collect()
}

/// The simplices as sets of coordinate tuples, so that runs on differently ordered input compare.
fn geometric_simplices(h: &ConvexHullNd) -> Vec<Vec<Vec<i64>>> {
    let mut out: Vec<Vec<Vec<i64>>> = h
        .simplices
        .iter()
        .map(|s| {
            let mut v: Vec<Vec<i64>> = s.iter().map(|&i| h.points[i].iter().map(|x| (x * 1e6).round() as i64).collect()).collect();
            v.sort();
            v
        })
        .collect();
    out.sort();
    out
}

#[test]
fn merged_facets_of_cubes_are_the_polytopes_facets_with_a_canonical_triangulation() {
    // SciPy's ConvexHull of the d-cube has 2d facets (distinct hyperplanes: 6, 8, 10, 12 in 3 to 6 dimensions).
    // Qhull's `Qt` triangulates each into simplices that include zero-volume ones (58 in 4-D, 316 in 5-D,
    // 1356 in 6-D); here each facet is the pulling triangulation of the (d−1)-cube, which has (d−1)!
    // simplices (2, 6, 24 and 120), all of positive volume.
    for (d, per_facet) in [(3usize, 2usize), (4, 6), (5, 24), (6, 120)] {
        let h = ConvexHullNd::new(&cube(d)).unwrap();
        assert_eq!(h.facet_groups.len(), 2 * d, "d = {d}");
        assert!(h.facet_groups.iter().all(|g| g.len() == per_facet), "d = {d}");
        assert_eq!(h.simplices.len(), 2 * d * per_facet);
        assert!((h.volume - 1.0).abs() < 1e-9 && (h.area - 2.0 * d as f64).abs() < 1e-9);
        // A closed simplicial complex: every ridge is shared by two simplices, and the relation is symmetric.
        for (i, nb) in h.neighbors.iter().enumerate() {
            assert!(nb.iter().all(|&j| j != usize::MAX && h.neighbors[j].contains(&i)), "d = {d}: simplex {i}");
        }
        // Each simplex of a facet lies in that facet's hyperplane and none is flat.
        for g in &h.facet_groups {
            let e = &h.equations[g[0]];
            for &si in g {
                assert!(h.equations[si] == *e);
                assert!(h.simplices[si].iter().all(|&v| (h.points[v].iter().zip(&e[..d]).map(|(a, b)| a * b).sum::<f64>() + e[d]).abs() < 1e-9));
            }
        }
    }
}

#[test]
fn the_triangulation_of_a_merged_facet_does_not_depend_on_the_order_of_the_points() {
    for d in [3usize, 4, 5] {
        let pts = cube(d);
        let a = ConvexHullNd::new(&pts).unwrap();
        let mut rev = pts.clone();
        rev.reverse();
        let b = ConvexHullNd::new(&rev).unwrap();
        // A fixed shuffle.
        let mut shuffled = pts.clone();
        let n = shuffled.len();
        for i in 0..n {
            shuffled.swap(i, (i * 7 + 3) % n);
        }
        let c = ConvexHullNd::new(&shuffled).unwrap();
        assert_eq!(geometric_simplices(&a), geometric_simplices(&b), "d = {d}");
        assert_eq!(geometric_simplices(&a), geometric_simplices(&c), "d = {d}");
        // And growing the hull gives the same: start from half of the corners plus enough to span, add the rest.
        let start: Vec<usize> = std::iter::once(0).chain((0..d).map(|k| 1usize << k)).collect();
        let mut grown = ConvexHullNd::new(&start.iter().map(|&i| pts[i].clone()).collect::<Vec<_>>()).unwrap();
        grown.add_points(&(0..pts.len()).filter(|i| !start.contains(i)).map(|i| pts[i].clone()).collect::<Vec<_>>()).unwrap();
        assert_eq!(geometric_simplices(&a), geometric_simplices(&grown), "d = {d}");
    }
}

#[test]
fn delaunay_of_a_cube_has_no_zero_volume_simplices() {
    use lib_jsl_geometry::algorithms::hull_nd::DelaunayNd;
    // The d corners of a cube are cospherical: one cell, triangulated by pulling into d! simplices of equal
    // volume. SciPy's Qt gives 6, 22 and 108 (3 to 5 dimensions): fewer simplices in 4-D and 5-D, because
    // its cells are triangulated by a rule that depends on its internal numbering (the 3-cubes of the
    // 4-cube become 5 or 6 tetrahedra); none of its simplices is flat, as none of ours is.
    for d in [3usize, 4, 5] {
        let pts = cube(d);
        let t = DelaunayNd::new(&pts).unwrap();
        let fact: usize = (1..=d).product();
        assert_eq!(t.simplices.len(), fact, "d = {d}");
        let det = |s: &[usize]| -> f64 {
            let mut m: Vec<Vec<f64>> = s[1..].iter().map(|&i| (0..d).map(|k| pts[i][k] - pts[s[0]][k]).collect()).collect();
            let mut dt = 1.0;
            for k in 0..d {
                let p = (k..d).max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs())).unwrap();
                if m[p][k] == 0.0 {
                    return 0.0;
                }
                if p != k {
                    m.swap(p, k);
                    dt = -dt;
                }
                dt *= m[k][k];
                for i in k + 1..d {
                    let f = m[i][k] / m[k][k];
                    for j in k..d {
                        let v = m[k][j];
                        m[i][j] -= f * v;
                    }
                }
            }
            dt
        };
        assert!(t.simplices.iter().all(|s| (det(s).abs() - 1.0).abs() < 1e-9), "d = {d}");
        // The same triangulation for the points in the opposite order (this used to fail in 5-D: the lifted
        // hull's horizon did not close up when facets were nearly coplanar).
        let mut rev = pts.clone();
        rev.reverse();
        let r = DelaunayNd::new(&rev).unwrap();
        let geometric = |t: &DelaunayNd| -> Vec<Vec<Vec<i64>>> {
            let mut out: Vec<Vec<Vec<i64>>> = t.simplices.iter().map(|s| { let mut v: Vec<Vec<i64>> = s.iter().map(|&i| t.points[i].iter().map(|x| (x * 1e6).round() as i64).collect()).collect(); v.sort(); v }).collect();
            out.sort();
            out
        };
        assert_eq!(geometric(&t), geometric(&r), "d = {d}");
    }
}
