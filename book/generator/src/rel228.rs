//! The tables for release 2.28.0: the furthest-site Delaunay triangulation and the seeded
//! quadratic assignment problem against SciPy.

use crate::refs::Refs;
use crate::spectral::md_table;
use crate::write;
use lib_jsl_geometry::algorithms::hull_nd::DelaunayNd;
use lib_jsl_optimization::qap::{FaqOptions, qap_score, quadratic_assignment_seeded};
use ndarray::Array2;

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/rel228_reference.txt"));
    furthest(&refs);
    qap(&refs);
}

fn furthest(refs: &Refs) {
    let mut rows = Vec::new();
    for (d, n) in [(2usize, 25usize), (3, 18)] {
        let w = refs.get(&format!("furthest {d}"));
        let pts: Vec<Vec<f64>> = w[0].chunks(d).map(|c| c.to_vec()).collect();
        let t = DelaunayNd::new_furthest_site(&pts).unwrap();
        let mut ours: Vec<Vec<usize>> = t.simplices.iter().map(|s| { let mut s = s.clone(); s.sort_unstable(); s }).collect();
        ours.sort();
        let mut theirs: Vec<Vec<usize>> = w[1].chunks(d + 1).map(|c| c.iter().map(|&v| v as usize).collect()).collect();
        theirs.sort();
        let ok = ours == theirs;
        rows.push(vec![format!("{n} random points in {d}-D"), format!("{} / {}", ours.len(), theirs.len()), if ok { "identical".into() } else { "**differ**".to_string() }]);
    }
    write("geometry", "rel228_furthest.md", &md_table(&["Points", "Simplices, library / SciPy", "Sets of simplices"], &rows));
}

fn qap(refs: &Refs) {
    let mut rows = Vec::new();
    for n in [12usize, 20] {
        for maximize in [false, true] {
            let w = refs.get(&format!("qap {n} {}", if maximize { "True" } else { "False" }));
            let a = Array2::from_shape_vec((n, n), w[0].clone()).unwrap();
            let b = Array2::from_shape_vec((n, n), w[1].clone()).unwrap();
            let seeds: Vec<(usize, usize)> = w[2].chunks(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
            let opts = FaqOptions::with_partial_match(seeds.clone());
            let r = quadratic_assignment_seeded(&a, &b, &opts, maximize, None).unwrap();
            let want: Vec<usize> = w[3].iter().map(|&v| v as usize).collect();
            let unseeded = qap_score(&a, &b, &(0..n).collect::<Vec<_>>());
            rows.push(vec![
                format!("n = {n}, {} seeds, {}", seeds.len(), if maximize { "maximise" } else { "minimise" }),
                format!("{} ({} it.)", r.fun, r.nit),
                format!("{} ({} it.)", w[4][0], w[4][1]),
                if r.perm == want { "identical".into() } else { "**differs**".to_string() },
                format!("{unseeded}"),
            ]);
        }
    }
    write("optimization", "rel228_qap.md", &md_table(&["Instance", "Library: objective", "SciPy: objective", "Permutation", "Identity permutation, for scale"], &rows));
}
