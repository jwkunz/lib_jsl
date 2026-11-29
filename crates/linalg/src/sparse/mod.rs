//! Sparse matrices and solvers for large systems, following `scipy.sparse` and
//! `scipy.sparse.linalg`: COO, CSR and CSC storage; a sparse LU factorisation with a
//! fill-reducing column ordering (minimum degree, COLAMD, nested dissection or reverse
//! Cuthill-McKee; `spsolve`, `SparseLu`); Krylov
//! solvers (CG, MINRES, GMRES, LGMRES, BiCGSTAB, LSQR) for any [`LinearOperator`], with Jacobi,
//! incomplete-LU and incomplete-Cholesky preconditioners; a few eigenvalues or singular values by
//! Lanczos methods (`eigsh`, its shift-invert mode, `svds`) and of nonsymmetric matrices by Arnoldi's
//! (`eigs`, `eigs_shift_invert`); and `expm_multiply`. These are real (`f64`); complex matrices have their own storage, LU and
//! Krylov solvers (`ComplexCsrMatrix`, `ComplexSparseLu`, `cg_complex`, `gmres_complex`,
//! `bicgstab_complex`).
//!
//! See the book entry [Sparse matrices and iterative solvers](https://jwkunz.github.io/lib_jsl/book/linear_algebra/sparse.html).

mod amd;
mod arnoldi;
mod colamd;
mod complex;
mod direct;
mod dissection;
mod eigen;
mod expm;
mod formats;
mod ichol;
mod ilu;
mod iterative;
mod lgmres;

pub use arnoldi::{EigsOptions, EigsResult, EigsWhich, eigs, eigs_shift_invert};
pub use colamd::{colamd, symamd};
pub use complex::{ComplexCooMatrix, ComplexCsrMatrix, ComplexIterativeOptions, ComplexIterativeResult, ComplexJacobi, ComplexLinearOperator, ComplexSparseLu, bicgstab_complex, cg_complex, gmres_complex, spsolve_complex, spsolve_complex_colamd};
pub use dissection::nested_dissection;
pub use amd::minimum_degree;
pub use direct::{Ordering, SparseLu, bandwidth, minimum_degree_exact, reverse_cuthill_mckee, spsolve};
pub use eigen::{EigenPairs, Which, eigsh, eigsh_shift_invert, svds};
pub use expm::expm_multiply;
pub use ichol::{IcOrdering, IncompleteCholesky};
pub use ilu::Ilu;
pub use formats::{CooMatrix, CscMatrix, CsrMatrix};
pub use lgmres::{LgmresSolver, lgmres};
pub use iterative::{FnOperator, IterativeOptions, IterativeResult, Jacobi, LinearOperator, LsmrOptions, LsmrResult, bicgstab, cg, gmres, lsmr, lsqr, minres};

#[cfg(test)]
mod tests {
    use super::*;

    /// The 5-point Laplacian on an `m × m` grid (SPD, n = m²).
    fn poisson(m: usize) -> CsrMatrix {
        let mut coo = CooMatrix::new(m * m, m * m);
        for i in 0..m {
            for j in 0..m {
                let k = i * m + j;
                coo.push(k, k, 4.0);
                if i > 0 {
                    coo.push(k, k - m, -1.0);
                }
                if i + 1 < m {
                    coo.push(k, k + m, -1.0);
                }
                if j > 0 {
                    coo.push(k, k - 1, -1.0);
                }
                if j + 1 < m {
                    coo.push(k, k + 1, -1.0);
                }
            }
        }
        coo.to_csr().unwrap()
    }

    fn residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        a.matvec(x).iter().zip(b).map(|(p, q)| (p - q).powi(2)).sum::<f64>().sqrt()
    }

    #[test]
    fn formats_round_trip_and_multiply() {
        let a = CsrMatrix::from_triplets(3, 4, &[0, 2, 1, 0, 2], &[1, 3, 0, 1, 0], &[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(a.get(0, 1), 5.0);
        assert_eq!(a.nnz(), 4);
        assert_eq!(a.to_csc().to_csr(), a);
        let d = a.to_dense();
        let p = a.matmul(&a.transpose()).unwrap().to_dense();
        assert!((p - d.dot(&d.t())).iter().all(|v| v.abs() < 1e-14));
    }

    #[test]
    fn direct_and_iterative_solvers_agree() {
        let a = poisson(12);
        let n = a.nrows;
        let b: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
        let x = spsolve(&a, &b).unwrap();
        assert!(residual(&a, &x, &b) < 1e-11);
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        for r in [cg(&a, &b, None, None, o).unwrap(), bicgstab(&a, &b, None, None, o).unwrap(), gmres(&a, &b, None, None, 30, o).unwrap(), minres(&a, &b, None, o).unwrap()] {
            assert!(r.converged, "{} iterations", r.iterations);
            assert!(x.iter().zip(&r.x).all(|(p, q)| (p - q).abs() < 1e-8));
        }
        let pre = Jacobi::new(&a).unwrap();
        assert!(cg(&a, &b, None, Some(&pre), o).unwrap().converged);
    }

    #[test]
    fn lanczos_finds_the_extreme_eigenvalues_of_the_laplacian() {
        let m = 10;
        let a = poisson(m);
        let (vals, vecs) = eigsh(&a, 3, Which::LargestAlgebraic, 0.0).unwrap();
        // Eigenvalues 4 − 2cos(iπ/(m+1)) − 2cos(jπ/(m+1)).
        let mut exact: Vec<f64> = (1..=m).flat_map(|i| (1..=m).map(move |j| 4.0 - 2.0 * (i as f64 * std::f64::consts::PI / (m + 1) as f64).cos() - 2.0 * (j as f64 * std::f64::consts::PI / (m + 1) as f64).cos())).collect();
        exact.sort_by(f64::total_cmp);
        let top = &exact[exact.len() - 3..];
        for (v, e) in vals.iter().zip(top) {
            assert!((v - e).abs() < 1e-8, "{vals:?} vs {top:?}");
        }
        let av = a.matvec(&vecs.column(2).to_vec());
        assert!(av.iter().zip(vecs.column(2)).all(|(p, q)| (p - vals[2] * q).abs() < 1e-6));
        let (s, _, _) = svds(&a, 2, 0.0).unwrap();
        assert!((s[0] - top[2]).abs() < 1e-8);
    }

    #[test]
    fn deflation_finds_both_copies_of_a_repeated_eigenvalue() {
        // On a square grid λ(i, j) = λ(j, i): the second and third largest eigenvalues coincide.
        let m = 30;
        let (vals, vecs) = eigsh(&poisson(m), 4, Which::LargestAlgebraic, 0.0).unwrap();
        let h = std::f64::consts::PI / (m + 1) as f64;
        let lam = |i: usize, j: usize| 4.0 - 2.0 * (i as f64 * h).cos() - 2.0 * (j as f64 * h).cos();
        let mut exact: Vec<f64> = (1..=m).flat_map(|i| (1..=m).map(move |j| (i, j))).map(|(i, j)| lam(i, j)).collect();
        exact.sort_by(f64::total_cmp);
        let top = &exact[exact.len() - 4..];
        for (v, e) in vals.iter().zip(top) {
            assert!((v - e).abs() < 1e-10, "{vals:?} vs {top:?}");
        }
        let gram = vecs.t().dot(&vecs);
        assert!(gram.indexed_iter().all(|((i, j), g)| (g - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10));
    }

    #[test]
    fn lsmr_solves_damped_least_squares() {
        let mut coo = CooMatrix::new(30, 8);
        for i in 0..30 {
            coo.push(i, i % 8, 1.0 + 0.1 * i as f64);
            coo.push(i, (3 * i + 1) % 8, -0.5 + 0.03 * i as f64);
        }
        let a = coo.to_csr().unwrap();
        let b: Vec<f64> = (0..30).map(|i| (0.3 * i as f64).sin()).collect();
        for damp in [0.0, 0.7] {
            let r = lsmr(&a, &b, LsmrOptions { atol: 1e-14, btol: 1e-14, max_iterations: Some(100), ..LsmrOptions::with_damp(damp) }).unwrap();
            assert!((1..=2).contains(&r.istop) || r.istop == 4 || r.istop == 5, "{}", r.istop);
            // Aᵀ(b − A x) − λ² x = 0.
            let res: Vec<f64> = a.matvec(&r.x).iter().zip(&b).map(|(p, q)| q - p).collect();
            let g: Vec<f64> = a.rmatvec(&res).iter().zip(&r.x).map(|(p, x)| p - damp * damp * x).collect();
            assert!(g.iter().all(|v| v.abs() < 1e-10), "{g:?}");
            assert!((r.normar - g.iter().map(|v| v * v).sum::<f64>().sqrt()).abs() < 1e-8);
        }
    }

    #[test]
    fn lsqr_matches_the_normal_equations() {
        // A 30 × 8 matrix with a few entries per row.
        let mut coo = CooMatrix::new(30, 8);
        for i in 0..30 {
            coo.push(i, i % 8, 1.0 + 0.1 * i as f64);
            coo.push(i, (3 * i + 1) % 8, -0.5 + 0.03 * i as f64);
        }
        let a = coo.to_csr().unwrap();
        let b: Vec<f64> = (0..30).map(|i| (0.3 * i as f64).sin()).collect();
        let r = lsqr(&a, &b, IterativeOptions { rtol: 1e-12, ..Default::default() }).unwrap();
        assert!(r.converged);
        // Aᵀ(b − A x) = 0 at the least-squares solution.
        let res: Vec<f64> = a.matvec(&r.x).iter().zip(&b).map(|(p, q)| q - p).collect();
        assert!(a.rmatvec(&res).iter().all(|g| g.abs() < 1e-9));
        let (s, u, v) = svds(&a, 3, 0.0).unwrap();
        let dense = a.to_dense();
        for c in 0..3 {
            let av = dense.dot(&v.column(c));
            assert!(av.iter().zip(u.column(c)).all(|(p, q)| (p - s[c] * q).abs() < 1e-9));
        }
    }

    #[test]
    fn minimum_degree_reduces_fill_and_ilu_preconditions() {
        let a = poisson(20);
        let natural = SparseLu::factor(&a, Ordering::Natural).unwrap().nnz();
        let md = SparseLu::factor(&a, Ordering::MinimumDegree).unwrap().nnz();
        let rcm = SparseLu::factor(&a, Ordering::ReverseCuthillMcKee).unwrap().nnz();
        assert!(md < rcm && rcm <= natural, "md {md} rcm {rcm} natural {natural}");
        let mut perm = minimum_degree(&a);
        perm.sort_unstable();
        assert_eq!(perm, (0..a.nrows).collect::<Vec<_>>());
        let b: Vec<f64> = (0..a.nrows).map(|i| (i as f64).cos()).collect();
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        let plain = cg(&a, &b, None, None, o).unwrap().iterations;
        let ilu0 = Ilu::ilu0(&a).unwrap();
        assert_eq!(ilu0.nnz(), a.nnz());
        let with = gmres(&a, &b, None, Some(&ilu0), 50, o).unwrap();
        assert!(with.converged && with.iterations < plain / 2, "{} vs {plain}", with.iterations);
        let ilut = Ilu::ilut(&a, 1e-12, 1000).unwrap();
        // With no dropping ILUT is the exact LU, so one iteration suffices.
        assert!(gmres(&a, &b, None, Some(&ilut), 50, o).unwrap().iterations <= 2);
    }

    #[test]
    fn shift_invert_finds_interior_eigenvalues() {
        let m = 12;
        let a = poisson(m);
        let h = std::f64::consts::PI / (m + 1) as f64;
        let mut exact: Vec<f64> = (1..=m).flat_map(|i| (1..=m).map(move |j| 4.0 - 2.0 * (i as f64 * h).cos() - 2.0 * (j as f64 * h).cos())).collect();
        exact.sort_by(f64::total_cmp);
        let sigma = 3.3;
        let mut near: Vec<f64> = exact.clone();
        near.sort_by(|x, y| (x - sigma).abs().total_cmp(&(y - sigma).abs()));
        let mut want: Vec<f64> = near[..5].to_vec();
        want.sort_by(f64::total_cmp);
        let (vals, _) = eigsh_shift_invert(&a, 5, sigma, 0.0).unwrap();
        for (v, w) in vals.iter().zip(&want) {
            assert!((v - w).abs() < 1e-10, "{vals:?} vs {want:?}");
        }
    }

    /// A random sparse unsymmetric matrix with a dominant diagonal.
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
                coo.push(i, next() % n, (next() % 9) as f64 / 4.0 - 1.0);
            }
        }
        coo.to_csr().unwrap()
    }

    fn is_permutation(q: &[usize], n: usize) -> bool {
        let mut seen = vec![false; n];
        q.len() == n && q.iter().all(|&c| c < n && !std::mem::replace(&mut seen[c], true))
    }

    #[test]
    fn colamd_and_nested_dissection_give_permutations_and_solve() {
        for a in [poisson(25), random_unsymmetric(400, 3, 7)] {
            let n = a.nrows;
            let b: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64 - 6.0).collect();
            for q in [colamd(&a), nested_dissection(&a)] {
                assert!(is_permutation(&q, n));
                let x = SparseLu::factor_with_order(&a, &q).unwrap().solve(&b).unwrap();
                assert!(residual(&a, &x, &b) < 1e-9);
            }
        }
        assert!(SparseLu::factor_with_order(&poisson(3), &[0, 1, 2]).is_err());
    }

    #[test]
    fn symamd_orders_symmetric_matrices_like_minimum_degree() {
        let a = poisson(40);
        let fill = |q: Vec<usize>| SparseLu::factor_with_order(&a, &q).unwrap().nnz();
        let q = symamd(&a);
        assert!(is_permutation(&q, a.nrows));
        let (sy, co, md) = (fill(q), fill(colamd(&a)), fill(minimum_degree(&a)));
        assert!(sy < co, "symmetric {sy} against column ordering {co}");
        assert!((sy as f64) < 1.3 * md as f64, "{sy} against {md}");
    }

    #[test]
    fn colamd_handles_rectangular_dense_and_empty_columns() {
        // 150 x 170: column 3 is dense and columns 140..170 are empty.
        let mut coo = CooMatrix::new(150, 170);
        for i in 0..150 {
            coo.push(i, 3, 1.0);
            coo.push(i, i % 140, 2.0);
            coo.push(i, (i + 7) % 140, 1.0);
        }
        let a = coo.to_csr().unwrap();
        let q = colamd(&a);
        assert!(is_permutation(&q, 170));
        assert_eq!(q[139], 3, "the dense column comes after the others and before the empty ones");
        assert!(q[140..].iter().all(|&c| c >= 140));
    }

    #[test]
    fn minimum_degree_orderings_are_close_to_the_exact_one() {
        let a = poisson(60);
        let fill = |q: Vec<usize>| SparseLu::factor_with_order(&a, &q).unwrap().nnz();
        let (amd, exact, nd, nat) = (fill(minimum_degree(&a)), fill(minimum_degree_exact(&a)), fill(nested_dissection(&a)), fill((0..a.nrows).collect()));
        assert!(amd < nat / 3 && nd < nat / 3, "{amd} {nd} against natural {nat}");
        assert!((amd as f64) < 1.1 * exact as f64, "approximate {amd} against exact {exact}");
        assert!((nd as f64) < 1.3 * amd as f64, "nested dissection {nd} against {amd}");
    }

    #[test]
    fn minimum_degree_handles_disconnected_and_dense_patterns() {
        // Two components and an isolated vertex.
        let mut coo = CooMatrix::new(7, 7);
        for (i, j) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)] {
            coo.push(i, j, 1.0);
            coo.push(j, i, 1.0);
        }
        for i in 0..7 {
            coo.push(i, i, 4.0);
        }
        let a = coo.to_csr().unwrap();
        assert!(is_permutation(&minimum_degree(&a), 7));
        // A dense matrix and an arrowhead.
        let mut d = CooMatrix::new(30, 30);
        for i in 0..30 {
            for j in 0..30 {
                d.push(i, j, if i == j { 40.0 } else { 1.0 });
            }
        }
        let q = minimum_degree(&d.to_csr().unwrap());
        assert!(is_permutation(&q, 30));
        let mut arrow = CooMatrix::new(40, 40);
        for i in 0..40 {
            arrow.push(i, i, 4.0);
            arrow.push(0, i, 1.0);
            arrow.push(i, 0, 1.0);
        }
        let arrow = arrow.to_csr().unwrap();
        let q = minimum_degree(&arrow);
        let nnz = |q: &[usize]| SparseLu::factor_with_order(&arrow, q).unwrap().nnz();
        let natural: Vec<usize> = (0..40).collect();
        assert_eq!(nnz(&q), nnz(&minimum_degree_exact(&arrow)), "no fill beyond the arrowhead");
        assert!(nnz(&q) * 5 < nnz(&natural), "the hub first (natural order) fills the matrix");
    }

    #[test]
    fn incomplete_cholesky_preconditions_cg() {
        let a = poisson(30);
        let b: Vec<f64> = (0..a.nrows).map(|i| (i as f64 * 0.3).sin()).collect();
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        let plain = cg(&a, &b, None, None, o).unwrap().iterations;
        let ic0 = IncompleteCholesky::ic0(&a).unwrap();
        assert_eq!(ic0.nnz(), (a.nnz() + a.nrows) / 2);
        let with0 = cg(&a, &b, None, Some(&ic0), o).unwrap();
        assert!(with0.converged && with0.iterations * 2 < plain, "{} vs {plain}", with0.iterations);
        // ICT with no dropping is the exact factor: one iteration.
        let exact = IncompleteCholesky::ict(&a, 0.0, usize::MAX).unwrap();
        assert!(cg(&a, &b, None, Some(&exact), o).unwrap().iterations <= 2);
        let ict = IncompleteCholesky::ict(&a, 1e-2, 12).unwrap();
        assert!(cg(&a, &b, None, Some(&ict), o).unwrap().iterations < with0.iterations);
    }

    #[test]
    fn refactoring_with_new_values_matches_a_fresh_factorisation() {
        let a = poisson(12);
        let n = a.nrows;
        let lu = SparseLu::factor(&a, Ordering::MinimumDegree).unwrap();
        // The same pattern, new values: a Newton matrix `I h − J` with another step size.
        let shifted = a.add(1.0, &CsrMatrix::identity(n), 3.7).unwrap();
        let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
        let re = lu.refactor(&shifted).unwrap();
        let fresh = SparseLu::factor_with_order(&shifted, &minimum_degree(&a)).unwrap();
        let (x1, x2) = (re.solve(&b).unwrap(), fresh.solve(&b).unwrap());
        assert!(x1.iter().zip(&x2).all(|(p, q)| (p - q).abs() < 1e-12), "{:?}", &x1[..3]);
        let r = shifted.matvec(&x1);
        assert!(r.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-10));
        assert_eq!(re.nnz(), lu.nnz());
        // A different pattern is refused, and so is a matrix that the pivot sequence does not suit.
        let mut off = CooMatrix::new(n, n);
        for i in 0..n {
            for p in a.indptr[i]..a.indptr[i + 1] {
                off.push(i, a.indices[p], a.data[p]);
            }
        }
        off.push(0, n - 1, 0.5); // an entry outside the pattern
        assert!(lu.refactor(&off.to_csr().unwrap()).is_err());
        let mut coo = CooMatrix::new(n, n);
        for i in 0..n {
            for p in a.indptr[i]..a.indptr[i + 1] {
                // Make the diagonal tiny and the off-diagonals large: the old pivots are poor.
                coo.push(i, a.indices[p], if a.indices[p] == i { 1e-9 } else { 1.0 });
            }
        }
        assert!(lu.refactor(&coo.to_csr().unwrap()).is_err());
    }

    #[test]
    fn incomplete_cholesky_of_level_k_and_modified() {
        let a = poisson(30);
        let b: Vec<f64> = (0..a.nrows).map(|i| (i as f64 * 0.3).sin()).collect();
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        let iters = |m: &IncompleteCholesky| cg(&a, &b, None, Some(m), o).unwrap().iterations;
        // Level 0 is IC(0): the same factor, and the same iteration count.
        let ic0 = IncompleteCholesky::ic0(&a).unwrap();
        let l0 = IncompleteCholesky::ic_k(&a, 0, false).unwrap();
        assert_eq!(l0.nnz(), ic0.nnz());
        assert_eq!(iters(&l0), iters(&ic0));
        // More levels: more fill, fewer iterations; enough levels give the exact factor.
        let (l1, l2) = (IncompleteCholesky::ic_k(&a, 1, false).unwrap(), IncompleteCholesky::ic_k(&a, 2, false).unwrap());
        assert!(l0.nnz() < l1.nnz() && l1.nnz() < l2.nnz());
        assert!(iters(&l1) < iters(&l0) && iters(&l2) < iters(&l1), "{} {} {}", iters(&l0), iters(&l1), iters(&l2));
        let full = IncompleteCholesky::ic_k(&a, 1000, false).unwrap();
        assert!(iters(&full) <= 2);
        // MIC(0): L Lᵀ has the row sums of A (the Poisson matrix needs no shift), and takes fewer
        // iterations than IC(0) (36 → 26 here; the gap widens with the grid).
        let mic = IncompleteCholesky::ic_k(&a, 0, true).unwrap();
        assert_eq!(mic.shift(), 0.0);
        let ones = vec![1.0; a.nrows];
        let back = mic.solve(&a.matvec(&ones));
        assert!(back.iter().all(|v| (v - 1.0).abs() < 1e-9), "{:?}", &back[..3]);
        assert!(iters(&mic) < iters(&l0), "{} vs {}", iters(&mic), iters(&l0));
    }

    #[test]
    fn ordered_incomplete_cholesky_preconditions_the_original_system() {
        // A Laplacian numbered in a scrambled order: the same matrix up to a permutation.
        let m = 25;
        let a0 = poisson(m);
        let n = a0.nrows;
        let scramble: Vec<usize> = (0..n).map(|i| (i * 211) % n).collect(); // 211 is coprime with 625
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for p in a0.indptr[i]..a0.indptr[i + 1] {
                r.push(scramble[i]);
                c.push(scramble[a0.indices[p]]);
                v.push(a0.data[p]);
            }
        }
        let a = CsrMatrix::from_triplets(n, n, &r, &c, &v).unwrap();
        let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        let iters = |ic: &IncompleteCholesky| cg(&a, &b, None, Some(ic), o).unwrap().iterations;
        let natural = IncompleteCholesky::ordered(&a, IcOrdering::Natural, |m| IncompleteCholesky::ic_k(m, 1, false)).unwrap();
        let rcm = IncompleteCholesky::ordered(&a, IcOrdering::ReverseCuthillMcKee, |m| IncompleteCholesky::ic_k(m, 1, false)).unwrap();
        let amd = IncompleteCholesky::ordered(&a, IcOrdering::MinimumDegree, |m| IncompleteCholesky::ic_k(m, 1, false)).unwrap();
        // The exact factor, in any order, solves in one or two iterations: the permutation is applied right.
        let exact = IncompleteCholesky::ordered(&a, IcOrdering::MinimumDegree, |m| IncompleteCholesky::ic_k(m, 1000, false)).unwrap();
        assert!(iters(&exact) <= 2, "{}", iters(&exact));
        // Ordering restores the structure that the scrambled numbering hid.
        assert!(iters(&rcm) < iters(&natural), "{} vs {}", iters(&rcm), iters(&natural));
        assert!(iters(&amd) > 0 && cg(&a, &b, None, Some(&amd), o).unwrap().converged);
    }

    #[test]
    fn incomplete_cholesky_shifts_on_breakdown() {
        // An SPD matrix whose IC(0) breaks down without a shift: a diagonally weak M-matrix variant.
        let n = 40;
        let mut coo = CooMatrix::new(n, n);
        for i in 0..n {
            coo.push(i, i, 1.0);
            for d in [1usize, 2, 3] {
                if i + d < n {
                    coo.push(i, i + d, 0.3);
                    coo.push(i + d, i, 0.3);
                }
            }
        }
        let a = coo.to_csr().unwrap();
        let ic = IncompleteCholesky::ic0(&a).unwrap();
        assert!(ic.shift() >= 0.0);
        let b = vec![1.0; n];
        let o = IterativeOptions { rtol: 1e-9, ..Default::default() };
        assert!(cg(&a, &b, None, Some(&ic), o).unwrap().converged);
        assert!(IncompleteCholesky::ic0_shifted(&poisson(3).add(1.0, &CsrMatrix::identity(9), -5.0).unwrap(), 0.0).is_err());
    }

    use num_complex::Complex;

    /// A complex symmetric (not Hermitian) matrix: the 5-point Laplacian plus `shift + i damping`.
    fn helmholtz(m: usize, shift: f64, damping: f64) -> ComplexCsrMatrix {
        let real = poisson(m);
        let n = m * m;
        let mut coo = ComplexCooMatrix::new(n, n);
        for i in 0..n {
            for p in real.indptr[i]..real.indptr[i + 1] {
                coo.push(i, real.indices[p], Complex::new(real.data[p], 0.0));
            }
            coo.push(i, i, Complex::new(shift, damping));
        }
        coo.to_csr().unwrap()
    }

    fn crhs(n: usize) -> Vec<Complex<f64>> {
        (0..n).map(|i| Complex::new(((i * 7) % 11) as f64 - 5.0, ((i * 3) % 5) as f64 - 2.0)).collect()
    }

    fn cresidual(a: &ComplexCsrMatrix, x: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
        a.matvec(x).iter().zip(b).map(|(p, q)| (p - q).norm_sqr()).sum::<f64>().sqrt()
    }

    #[test]
    fn complex_matrices_products_and_conversions() {
        let a = helmholtz(5, 1.0, 0.7);
        let d = a.to_dense();
        // Round trip through dense, and the products against dense ones.
        assert_eq!(ComplexCsrMatrix::from_dense(&d, 0.0), a);
        let at = a.adjoint();
        let dense_adj = d.t().mapv(|v| v.conj());
        assert!((at.to_dense() - &dense_adj).iter().all(|v| v.norm() < 1e-15));
        let p = a.matmul(&at).unwrap().to_dense();
        assert!((p - d.dot(&dense_adj)).iter().all(|v| v.norm() < 1e-13));
        let x = crhs(25);
        let dense_ax: Vec<Complex<f64>> = (0..25).map(|i| (0..25).map(|j| d[(i, j)] * x[j]).sum()).collect();
        assert!(a.matvec(&x).iter().zip(&dense_ax).all(|(p, q)| (p - q).norm() < 1e-13));
        assert!(a.rmatvec(&x).iter().zip(at.matvec(&x)).all(|(p, q)| (p - q).norm() < 1e-13));
        // From real and imaginary parts, and the sum.
        let re = poisson(5);
        let im = CsrMatrix::identity(25);
        let z = ComplexCsrMatrix::from_real_imag(&re, &im).unwrap();
        assert_eq!(z.diagonal()[3], Complex::new(4.0, 1.0));
        let s = z.add(Complex::new(2.0, 0.0), &z.conj(), Complex::new(0.0, 0.0)).unwrap();
        assert_eq!(s.diagonal()[0], Complex::new(8.0, 2.0));
    }

    #[test]
    fn complex_direct_and_krylov_solvers_agree() {
        let a = helmholtz(12, 1.5, 0.8);
        let n = a.nrows;
        let b = crhs(n);
        for ordering in [Ordering::Natural, Ordering::ReverseCuthillMcKee, Ordering::MinimumDegree] {
            let x = ComplexSparseLu::factor(&a, ordering).unwrap().solve(&b).unwrap();
            assert!(cresidual(&a, &x, &b) < 1e-10, "{ordering:?}");
        }
        assert!(cresidual(&a, &spsolve_complex(&a, &b).unwrap(), &b) < 1e-10);
        assert!(cresidual(&a, &spsolve_complex_colamd(&a, &b).unwrap(), &b) < 1e-10);
        let o = IterativeOptions { rtol: 1e-10, ..Default::default() };
        let jac = ComplexJacobi::new(&a).unwrap();
        for r in [gmres_complex(&a, &b, None, None, 30, o).unwrap(), gmres_complex(&a, &b, None, Some(&jac), 30, o).unwrap(), bicgstab_complex(&a, &b, None, None, o).unwrap(), bicgstab_complex(&a, &b, None, Some(&jac), o).unwrap()] {
            assert!(r.converged && cresidual(&a, &r.x, &b) < 1e-8 * norm2c(&b), "{} iterations", r.iterations);
        }
        // A singular matrix is refused.
        let mut z = ComplexCooMatrix::new(2, 2);
        z.push(0, 0, Complex::new(1.0, 0.0));
        z.push(1, 0, Complex::new(2.0, 0.0));
        assert!(ComplexSparseLu::factor(&z.to_csr().unwrap(), Ordering::Natural).is_err());
    }

    fn norm2c(v: &[Complex<f64>]) -> f64 {
        v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    #[test]
    fn complex_cg_on_a_hermitian_positive_definite_matrix() {
        // H = Bᴴ B + I with a complex banded B.
        let n = 60;
        let mut coo = ComplexCooMatrix::new(n, n);
        for i in 0..n {
            coo.push(i, i, Complex::new(2.0, 0.0));
            if i + 1 < n {
                coo.push(i, i + 1, Complex::new(-0.5, 0.7));
                coo.push(i + 1, i, Complex::new(0.3, -0.2));
            }
        }
        let bm = coo.to_csr().unwrap();
        let h = bm.adjoint().matmul(&bm).unwrap().add(Complex::new(1.0, 0.0), &ComplexCsrMatrix::from_dense(&ndarray::Array2::from_shape_fn((n, n), |(i, j)| if i == j { Complex::new(1.0, 0.0) } else { Complex::new(0.0, 0.0) }), 0.0), Complex::new(1.0, 0.0)).unwrap();
        let b = crhs(n);
        let o = IterativeOptions { rtol: 1e-12, ..Default::default() };
        let r = cg_complex(&h, &b, None, None, o).unwrap();
        assert!(r.converged && cresidual(&h, &r.x, &b) < 1e-9, "{}", r.iterations);
        let x = spsolve_complex(&h, &b).unwrap();
        assert!(r.x.iter().zip(&x).all(|(p, q)| (p - q).norm() < 1e-8));
        let jac = ComplexJacobi::new(&h).unwrap();
        assert!(cg_complex(&h, &b, None, Some(&jac), o).unwrap().converged);
    }
}
