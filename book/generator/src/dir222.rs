//! Tables and figures for release 2.22.0 (linear algebra chapter, sparse direct solvers):
//! COLAMD and nested dissection against SuperLU's orderings, and incomplete Cholesky
//! preconditioning of conjugate gradients.

use crate::refs::{Refs, max_rel_diff};
use crate::spectral::md_table;
use crate::svg::{Heatmap, Legend, Plot, Series, Style};
use crate::write;
use lib_jsl_linalg::sparse::{CooMatrix, CsrMatrix, IncompleteCholesky, IterativeOptions, Jacobi, Ordering, SparseLu, cg, colamd, minimum_degree, minimum_degree_exact, nested_dissection, symamd};
use std::time::Instant;

const CHAPTER: &str = "linear_algebra";

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/dir222_reference.txt"));
    fill_table(&refs);
    scaling(&refs);
    ichol_table(&refs);
    ordering_figure();
}

fn grid(m: usize, east: f64, west: f64, north: f64, south: f64, centre: f64) -> CsrMatrix {
    let mut coo = CooMatrix::new(m * m, m * m);
    for i in 0..m {
        for j in 0..m {
            let k = i * m + j;
            coo.push(k, k, centre);
            if j + 1 < m {
                coo.push(k, k + 1, east);
            }
            if j > 0 {
                coo.push(k, k - 1, west);
            }
            if i + 1 < m {
                coo.push(k, k + m, north);
            }
            if i > 0 {
                coo.push(k, k - m, south);
            }
        }
    }
    coo.to_csr().unwrap()
}

fn laplacian(m: usize) -> CsrMatrix {
    grid(m, -1.0, -1.0, -1.0, -1.0, 4.0)
}

fn laplacian3(k: usize) -> CsrMatrix {
    let mut coo = CooMatrix::new(k * k * k, k * k * k);
    for x in 0..k {
        for y in 0..k {
            for z in 0..k {
                let p = (x * k + y) * k + z;
                coo.push(p, p, 6.0);
                for (dx, dy, dz) in [(1i64, 0i64, 0i64), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                    let (a, b, c) = (x as i64 + dx, y as i64 + dy, z as i64 + dz);
                    if (0..k as i64).contains(&a) && (0..k as i64).contains(&b) && (0..k as i64).contains(&c) {
                        coo.push(p, ((a as usize * k) + b as usize) * k + c as usize, -1.0);
                    }
                }
            }
        }
    }
    coo.to_csr().unwrap()
}

/// The random unsymmetric matrix of `make_dir222_refs.py`: a 64-bit LCG, a dominant diagonal and
/// `per_row` further entries in each row.
fn random_unsymmetric(n: usize, per_row: usize, seed: u64) -> CsrMatrix {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.0 + (next() % 7) as f64);
        for _ in 0..per_row {
            let j = next() % n;
            let v = ((next() % 8) + 1) as f64 / 8.0 * if next() % 2 == 1 { -1.0 } else { 1.0 };
            coo.push(i, j, v);
        }
    }
    coo.to_csr().unwrap()
}

fn fill_with(a: &CsrMatrix, q: &[usize]) -> usize {
    SparseLu::factor_with_order(a, q).unwrap().nnz()
}

fn fill_table(refs: &Refs) {
    let mut rows = Vec::new();
    for (key, label, a) in [
        ("laplacian 40", "2-D Laplacian, 40 × 40 grid (n = 1,600)", laplacian(40)),
        ("laplacian 3d 14", "3-D Laplacian, 14³ grid (n = 2,744)", laplacian3(14)),
        ("random 3000", "random unsymmetric, n = 3,000, 4 entries per row", random_unsymmetric(3000, 3, 222)),
        ("random 3000 dense", "random unsymmetric, n = 3,000, 7 entries per row", random_unsymmetric(3000, 6, 223)),
    ] {
        let w = refs.values(&format!("fill {key}"));
        let natural = SparseLu::factor(&a, Ordering::Natural).unwrap().nnz();
        let co = fill_with(&a, &colamd(&a));
        let md = fill_with(&a, &minimum_degree(&a));
        let sy = fill_with(&a, &symamd(&a));
        let nd = fill_with(&a, &nested_dissection(&a));
        rows.push(vec![label.to_string(), format!("{natural} / {}", w[0]), format!("{co} / {}", w[1]), format!("{md} / {}", w[2]), format!("{sy}"), format!("{nd}")]);
    }
    write(CHAPTER, "dir222_fill.md", &md_table(&["Matrix", "Natural: library / SciPy", "COLAMD: library / SciPy", "Minimum degree on A + Aᵀ: library / SciPy's MMD", "SYMAMD: library", "Nested dissection: library"], &rows));
}

/// Fill and arithmetic against grid size, with the time to compute each ordering.
fn scaling(refs: &Refs) {
    let mut rows = Vec::new();
    let (mut md_points, mut nd_points, mut mmd_points) = (Vec::new(), Vec::new(), Vec::new());
    for m in [50usize, 100, 200, 400, 800] {
        let a = laplacian(m);
        let t = Instant::now();
        let q = nested_dissection(&a);
        let t_nd = t.elapsed().as_secs_f64();
        let nd = SparseLu::factor_with_order(&a, &q).unwrap();
        let t = Instant::now();
        let q = minimum_degree(&a);
        let t_md = t.elapsed().as_secs_f64();
        let md = SparseLu::factor_with_order(&a, &q).unwrap();
        // The explicit-graph algorithm takes minutes at the larger sizes.
        let exact = if m <= 200 {
            let t = Instant::now();
            let q = minimum_degree_exact(&a);
            let t_ex = t.elapsed().as_secs_f64();
            format!("{} ({t_ex:.2} s)", SparseLu::factor_with_order(&a, &q).unwrap().nnz())
        } else {
            "—".to_string()
        };
        let w = refs.values(&format!("fill grid {m}"));
        let n = (m * m) as f64;
        md_points.push((n, md.nnz() as f64));
        nd_points.push((n, nd.nnz() as f64));
        mmd_points.push((n, w[1]));
        rows.push(vec![
            format!("{m} × {m}"),
            format!("{}", m * m),
            format!("{}", w[1]),
            format!("{} ({t_md:.2} s)", md.nnz()),
            exact,
            format!("{} ({t_nd:.2} s)", nd.nnz()),
            format!("{:.2e}", md.flops()),
            format!("{:.2e}", nd.flops()),
        ]);
    }
    write(CHAPTER, "dir222_scaling.md", &md_table(&["Grid", "Unknowns", "Fill, SuperLU's MMD", "Fill, `minimum_degree` (ordering time)", "Fill, `minimum_degree_exact` (ordering time)", "Fill, `nested_dissection` (ordering time)", "Flops, `minimum_degree`", "Flops, `nested_dissection`"], &rows));

    let mut plot = Plot::new("Fill per unknown of the LU factors of the 2-D Laplacian", "unknowns n = m²", "nnz(L + U) / n");
    plot.log_x = true;
    plot.legend = Legend::TopLeft;
    plot.series.push(Series::new("SuperLU's MMD", mmd_points.iter().map(|&(n, f)| (n, f / n)).collect(), Style::LineMarkers, 4));
    plot.series.push(Series::new("minimum degree (approximate)", md_points.iter().map(|&(n, f)| (n, f / n)).collect(), Style::LineMarkers, 0));
    plot.series.push(Series::new("nested dissection", nd_points.iter().map(|&(n, f)| (n, f / n)).collect(), Style::LineMarkers, 1));
    write(CHAPTER, "dir222_fill_growth.svg", &plot.render());
}

fn ichol_table(refs: &Refs) {
    let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
    let mut rows = Vec::new();
    for (key, label, a) in [
        ("laplacian 60", "2-D Laplacian, 60 × 60", laplacian(60)),
        ("laplacian 100", "2-D Laplacian, 100 × 100", laplacian(100)),
        ("anisotropic 80", "anisotropic 2-D (coupling ratio 100), 80 × 80", grid(80, -1.0, -1.0, -0.01, -0.01, 2.02)),
        ("laplacian 3d 20", "3-D Laplacian, 20³", laplacian3(20)),
    ] {
        let n = a.nrows;
        let b: Vec<f64> = (0..n).map(|i| (0.3 * i as f64).sin()).collect();
        let w = refs.values(&format!("cg {key}"));
        let plain = cg(&a, &b, None, None, o).unwrap().iterations;
        let jac = Jacobi::new(&a).unwrap();
        let jacobi = cg(&a, &b, None, Some(&jac), o).unwrap().iterations;
        let ic0 = IncompleteCholesky::ic0(&a).unwrap();
        let it0 = cg(&a, &b, None, Some(&ic0), o).unwrap().iterations;
        let ict = IncompleteCholesky::ict(&a, 1e-2, 15).unwrap();
        let it1 = cg(&a, &b, None, Some(&ict), o).unwrap().iterations;
        let ict2 = IncompleteCholesky::ict(&a, 1e-3, 30).unwrap();
        let it2 = cg(&a, &b, None, Some(&ict2), o).unwrap().iterations;
        let ic2 = IncompleteCholesky::ic_k(&a, 2, false).unwrap();
        let it_k = cg(&a, &b, None, Some(&ic2), o).unwrap().iterations;
        let mic = IncompleteCholesky::ic_k(&a, 0, true).unwrap();
        let it_m = cg(&a, &b, None, Some(&mic), o).unwrap().iterations;
        rows.push(vec![
            label.to_string(),
            format!("{plain} / {}", w[0]),
            format!("{jacobi} / {}", w[1]),
            format!("{it0} ({:.1}n)", ic0.nnz() as f64 / n as f64),
            format!("{it_m} ({:.1}n)", mic.nnz() as f64 / n as f64),
            format!("{it_k} ({:.1}n)", ic2.nnz() as f64 / n as f64),
            format!("{it1} ({:.1}n)", ict.nnz() as f64 / n as f64),
            format!("{it2} ({:.1}n)", ict2.nnz() as f64 / n as f64),
        ]);
    }
    write(CHAPTER, "dir222_ichol.md", &md_table(&["Matrix", "CG, no preconditioner: library / SciPy", "CG + Jacobi: library / SciPy", "CG + IC(0) (stored entries)", "CG + MIC(0)", "CG + IC(2)", "CG + ICT(10⁻², 15)", "CG + ICT(10⁻³, 30)"], &rows));

    // IC(0) against the textbook recurrences in NumPy: the preconditioned solve on a 20 × 20 grid.
    let a = laplacian(20);
    let n = a.nrows;
    let b: Vec<f64> = (0..n).map(|i| (0.17 * i as f64).cos()).collect();
    let ic = IncompleteCholesky::ic0(&a).unwrap();
    let w = refs.get("ic0 grid 20");
    let diff = max_rel_diff(&ic.solve(&b), &w[0]);
    let text = format!("`IncompleteCholesky::ic0` on the 20 × 20 Laplacian: the solve `(L Lᵀ)⁻¹ b` agrees with a dense NumPy implementation of the same recurrences to a relative {diff:.0e}; both factors hold {} entries ({} / {}) with shift {}.", ic.nnz(), ic.nnz(), w[1][0], ic.shift());
    write(CHAPTER, "dir222_ic0_check.md", &text);
}

/// Where each grid point of a 33 × 33 Laplacian falls in the nested dissection elimination order.
fn ordering_figure() {
    let m = 33;
    let a = laplacian(m);
    let q = nested_dissection(&a);
    let mut position = vec![0.0; m * m];
    for (k, &v) in q.iter().enumerate() {
        position[v] = k as f64 / (m * m) as f64;
    }
    let values: Vec<Vec<f64>> = (0..m).map(|i| (0..m).map(|j| position[i * m + j]).collect()).collect();
    let mut plot = Plot::new("Nested dissection on a 33 × 33 grid: position in the elimination order (dark first, light last)", "grid column", "grid row");
    plot.heatmap = Some(Heatmap { x: (0.0, m as f64), y: (0.0, m as f64), values, range: (0.0, 1.0) });
    plot.x_range = Some((0.0, m as f64));
    plot.y_range = Some((0.0, m as f64));
    write(CHAPTER, "dir222_dissection.svg", &plot.render());
}
