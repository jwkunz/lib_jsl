//! General eigenproblem timings against LAPACK: `cargo run --release --example eig_only [-- sizes...]`.
use lib_jsl_linalg_bench::*;
use std::hint::black_box;
use std::time::Instant;
fn best(f: impl Fn()) -> f64 {
    f();
    (0..5).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::INFINITY, f64::min)
}
fn main() {
    let sizes: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    for n in if sizes.is_empty() { vec![256, 512, 1024] } else { sizes } {
        let a = random_matrix(n, n, 1);
        let (l1, l2) = (best(|| drop(black_box(ours::eig(&a).0))), best(|| drop(black_box(ours::eig(&a)))));
        let (o1, o2) = (best(|| drop(black_box(lapack::eig(&a)))), 0.0);
        let _ = o2;
        println!("n={n}: eigvals {l1:.0} ms, eig {l2:.0} ms; LAPACK eig {o1:.0} ms  (ratio eig {:.2})", l2 / o1);
    }
}
