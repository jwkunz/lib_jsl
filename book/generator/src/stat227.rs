//! The table for release 2.27.0 (statistics chapter): Dunnett's confidence intervals against
//! SciPy's, whose own quasi-Monte Carlo noise is shown by running it with two seeds.

use crate::refs::{Refs, fmt_diff};
use crate::spectral::md_table;
use crate::write;
use lib_jsl_random::uniform_generator::UniformRNG;
use lib_jsl_statistics::mvn_cdf::{DunnettAlternative, dunnett_confidence_interval};

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/stat227_reference.txt"));
    let control = [7.40, 8.50, 7.20, 8.24, 9.84, 8.32];
    let a = [9.76, 8.80, 7.68, 9.36];
    let b = [12.80, 9.68, 12.16, 9.20, 10.55];
    let mut rows = Vec::new();
    for (name, alt) in [("two-sided", DunnettAlternative::TwoSided), ("greater", DunnettAlternative::Greater), ("less", DunnettAlternative::Less)] {
        for level in ["0.95", "0.9"] {
            let w = refs.get(&format!("dunnett ci {name} {level}"));
            let mut rng = UniformRNG::from_seed(5);
            let ci = dunnett_confidence_interval(&[&a, &b], &control, alt, level.parse().unwrap(), &mut rng).unwrap();
            let ours: Vec<f64> = ci.iter().map(|c| c.0).chain(ci.iter().map(|c| c.1)).collect();
            // The finite ends only (the infinite ones agree exactly).
            let diff = |x: &[f64], y: &[f64]| x.iter().zip(y).filter(|(p, q)| p.is_finite() && q.is_finite()).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
            rows.push(vec![
                format!("{name}, {}% confidence", (level.parse::<f64>().unwrap() * 100.0).round()),
                format!("[{:.3}, {:.3}] and [{:.3}, {:.3}]", ci[0].0, ci[0].1, ci[1].0, ci[1].1),
                fmt_diff(diff(&ours, &w[0])),
                fmt_diff(diff(&w[1], &w[0])),
            ]);
        }
    }
    write("statistics", "stat227_dunnett_ci.md", &md_table(&["Alternative and level", "Library: intervals for drug A and drug B", "Library vs SciPy (seed 1)", "SciPy seed 2 vs seed 1"], &rows));
}
