//! The table for release 2.29.0 (linear algebra chapter): complex sparse matrices against SciPy.

use crate::refs::Refs;
use crate::spectral::md_table;
use crate::write;
use lib_jsl_linalg::sparse::{ComplexCooMatrix, ComplexCsrMatrix, IterativeOptions, bicgstab_complex, cg_complex, gmres_complex, spsolve_complex};
use num_complex::Complex;

type C = Complex<f64>;

fn rhs(n: usize) -> Vec<C> {
    (0..n).map(|i| C::new(((i * 7) % 11) as f64 - 5.0, ((i * 3) % 5) as f64 - 2.0)).collect()
}

fn helmholtz(m: usize) -> ComplexCsrMatrix {
    let n = m * m;
    let mut coo = ComplexCooMatrix::new(n, n);
    for i in 0..m {
        for j in 0..m {
            let k = i * m + j;
            coo.push(k, k, C::new(4.0 + 1.5, 0.8));
            for (ok, kk) in [(j + 1 < m, k + 1), (j > 0, k.wrapping_sub(1)), (i + 1 < m, k + m), (i > 0, k.wrapping_sub(m))] {
                if ok {
                    coo.push(k, kk, C::new(-1.0, 0.0));
                }
            }
        }
    }
    coo.to_csr().unwrap()
}

fn hpd(n: usize) -> (ComplexCsrMatrix, ComplexCsrMatrix) {
    let mut coo = ComplexCooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, C::new(2.0, 0.0));
        if i + 1 < n {
            coo.push(i, i + 1, C::new(-0.5, 0.7));
            coo.push(i + 1, i, C::new(0.3, -0.2));
        }
    }
    let b = coo.to_csr().unwrap();
    let mut id = ComplexCooMatrix::new(n, n);
    for i in 0..n {
        id.push(i, i, C::new(1.0, 0.0));
    }
    let h = b.adjoint().matmul(&b).unwrap().add(C::new(1.0, 0.0), &id.to_csr().unwrap(), C::new(1.0, 0.0)).unwrap();
    (b, h)
}

fn rel_diff(x: &[C], y: &[C]) -> f64 {
    let num: f64 = x.iter().zip(y).map(|(a, b)| (a - b).norm_sqr()).sum::<f64>().sqrt();
    num / y.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

fn pairs(w: &[f64], w2: &[f64]) -> Vec<C> {
    w.iter().zip(w2).map(|(&r, &i)| C::new(r, i)).collect()
}

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/cs229_reference.txt"));
    let mut rows = Vec::new();
    // Complex symmetric (Helmholtz-like), 900 unknowns.
    let a = helmholtz(30);
    let b = rhs(a.nrows);
    let w = refs.get("helmholtz spsolve");
    let x_scipy = pairs(&w[0], &w[1]);
    let x = spsolve_complex(&a, &b).unwrap();
    rows.push(vec!["complex symmetric, n = 900".into(), "`spsolve` (sparse LU)".into(), "—".into(), format!("{:.0e}", rel_diff(&x, &x_scipy))]);
    let o = IterativeOptions { rtol: 1e-8, ..Default::default() };
    let g = gmres_complex(&a, &b, None, None, 30, o).unwrap();
    let w = refs.get("helmholtz gmres");
    rows.push(vec!["".into(), "`gmres` (restart 30)".into(), format!("{} / {}", g.iterations, w[0][0]), format!("{:.0e}", rel_diff(&g.x, &x_scipy))]);
    let bi = bicgstab_complex(&a, &b, None, None, o).unwrap();
    let w = refs.get("helmholtz bicgstab");
    rows.push(vec!["".into(), "`bicgstab`".into(), format!("{} / {}", bi.iterations, w[0][0]), format!("{:.0e}", rel_diff(&bi.x, &x_scipy))]);
    // Hermitian positive definite, 200 unknowns.
    let (bm, h) = hpd(200);
    let b = rhs(200);
    let w = refs.get("hpd spsolve");
    let x_scipy = pairs(&w[0], &w[1]);
    let x = spsolve_complex(&h, &b).unwrap();
    rows.push(vec!["Hermitian positive definite, n = 200".into(), "`spsolve` (sparse LU)".into(), "—".into(), format!("{:.0e}", rel_diff(&x, &x_scipy))]);
    let c = cg_complex(&h, &b, None, None, IterativeOptions { rtol: 1e-10, ..Default::default() }).unwrap();
    let w = refs.get("hpd cg");
    rows.push(vec!["".into(), "`cg`".into(), format!("{} / {}", c.iterations, w[0][0]), format!("{:.0e}", rel_diff(&c.x, &x_scipy))]);
    // The product B Bᴴ: the sum of moduli, the entry count and the Frobenius norm.
    let p = bm.matmul(&bm.adjoint()).unwrap();
    let w = refs.get("product");
    let frob = p.to_dense().iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let l1: f64 = p.data.iter().map(|v| v.norm()).sum();
    rows.push(vec!["product B Bᴴ, 200 × 200".into(), "`matmul`, `adjoint`".into(), format!("{} / {} entries", p.nnz(), w[0][1]), format!("{:.0e}", ((l1 - w[0][0]).abs() / w[0][0]).max((frob - w[1][0]).abs() / w[1][0]))]);
    write("linear_algebra", "cs229.md", &md_table(&["Matrix", "Operation", "Iterations or entries, library / SciPy", "Largest relative difference from SciPy's result"], &rows));
}
