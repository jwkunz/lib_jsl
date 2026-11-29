use lib_jsl_linalg::{Eig, EigVals};
use lib_jsl_linalg_bench::*;
use std::hint::black_box;
use std::time::Instant;
fn best(f: impl Fn()) -> f64 {
    f();
    (0..3).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::INFINITY, f64::min)
}
fn main() {
    for n in [512, 1024] {
        let a = random_matrix(n, n, 1);
        println!("n={n}: eigvals {:.0} ms, eig {:.0} ms", best(|| drop(black_box(a.eigvals().unwrap()))), best(|| drop(black_box(a.eig().unwrap()))));
    }
}
