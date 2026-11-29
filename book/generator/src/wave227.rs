//! The table for release 2.27.0 (special functions chapter): the spheroidal radial functions of the
//! second kind against SciPy, and the Wronskian residual of each (an independent check, since
//! `R1 R2' − R1' R2 = 1/(c (ξ² ∓ 1))` exactly).

use crate::refs::Refs;
use crate::spectral::md_table;
use crate::write;
use lib_jsl_special_functions::mathieu::{mathieu_modcem1, mathieu_modcem2, mathieu_modsem1, mathieu_modsem2};
use lib_jsl_special_functions::spheroidal::{obl_rad1, obl_rad2, pro_rad1, pro_rad2};

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/wave227_reference.txt"));
    let mut rows = Vec::new();
    for (kind, oblate, cases) in [
        ("prolate", false, vec![(0usize, 0usize, 1.0, 1.5), (0, 3, 2.0, 1.2), (1, 2, 0.5, 3.0), (2, 4, 3.5, 1.05), (3, 3, 8.0, 1.3), (0, 1, 15.0, 1.01), (4, 7, 2.5, 1.5), (2, 2, 20.0, 2.0)]),
        ("oblate", true, vec![(0, 0, 1.0, 0.5), (0, 3, 2.0, 1.2), (1, 2, 0.5, 3.0), (2, 4, 3.5, 0.05), (3, 3, 8.0, 0.3), (0, 1, 15.0, 0.01)]),
    ] {
        for (m, n, c, x) in cases {
            let w = &refs.get(&format!("{kind} {m} {n} {c:?} {x:?}"))[0];
            let (r1, r1p) = if oblate { obl_rad1(m, n, c, x) } else { pro_rad1(m, n, c, x) };
            let (r2, r2p) = if oblate { obl_rad2(m, n, c, x) } else { pro_rad2(m, n, c, x) };
            let want = 1.0 / (c * (x * x + if oblate { 1.0 } else { -1.0 }));
            let ours = ((r1 * r2p - r1p * r2) - want).abs() / want;
            let theirs = ((w[2] * w[1] - w[3] * w[0]) - want).abs() / want;
            let rel = (r2 - w[0]).abs() / r2.abs().max(1e-300);
            rows.push(vec![
                format!("{kind}, m = {m}, n = {n}, c = {c}, ξ = {x}"),
                format!("{r2:.10}"),
                format!("{:.10}", w[0]),
                format!("{rel:.0e}"),
                format!("{ours:.0e}"),
                format!("{theirs:.0e}"),
            ]);
        }
    }
    write("special_functions", "wave227.md", &md_table(&["Case", "Library R⁽²⁾", "SciPy R⁽²⁾", "Relative difference", "Wronskian residual, library", "Wronskian residual, SciPy"], &rows));
    mathieu_table();
}

/// The Wronskian of the modified Mathieu functions of the first and second kind, `2/π` for every
/// order, argument and `q`, at large `q` where no other reference is available.
fn mathieu_table() {
    let mut rows = Vec::new();
    for q in [10.0f64, 100.0, 1000.0, 5000.0, 10000.0, 20000.0] {
        let (mut worst, mut nan, mut total) = (0.0f64, 0, 0);
        for m in [0usize, 1, 2, 5, 10] {
            for z in [0.2, 1.0] {
                for (g1, g2, mm) in [(mathieu_modcem1 as fn(usize, f64, f64) -> (f64, f64), mathieu_modcem2 as fn(usize, f64, f64) -> (f64, f64), m), (mathieu_modsem1, mathieu_modsem2, m.max(1))] {
                    let ((y1, d1), (y2, d2)) = (g1(mm, q, z), g2(mm, q, z));
                    let w = y1 * d2 - d1 * y2;
                    total += 1;
                    if w.is_nan() {
                        nan += 1;
                    } else {
                        worst = worst.max((w - 2.0 / std::f64::consts::PI).abs() / (2.0 / std::f64::consts::PI));
                    }
                }
            }
        }
        rows.push(vec![format!("{q}"), format!("{worst:.0e}"), format!("{nan} of {total}")]);
    }
    write("special_functions", "wave227_mathieu.md", &md_table(&["q", "Largest relative deviation of the Wronskian from 2/π", "Cases returning NaN"], &rows));
}
