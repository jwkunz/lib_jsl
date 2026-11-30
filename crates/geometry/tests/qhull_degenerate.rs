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
