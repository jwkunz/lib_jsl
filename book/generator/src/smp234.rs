//! The tables for release 2.34.0 (random chapter): polynomial inversion of a density against SciPy's
//! `NumericalInversePolynomial`, and goodness-of-fit checks of the new samplers.

use crate::refs::Refs;
use crate::spectral::md_table;
use crate::write;
use lib_jsl_random::sampling::{FastGeneratorInversion, NumericalInversePolynomial, SimpleRatioUniforms};
use lib_jsl_random::uniform_generator::UniformRNG;
use lib_jsl_statistics::distributions::{Beta, ContinuousDistribution, Exponential, Gamma, LogNormal, Normal, StudentT};

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/smp234_reference.txt"));
    inversion(&refs);
    checks();
}

fn inversion(refs: &Refs) {
    let u: Vec<f64> = (1..1000).map(|k| k as f64 / 1000.0).collect();
    let mut rows = Vec::new();
    let cases: Vec<(&str, Box<dyn ContinuousDistribution>)> = vec![
        ("norm", Box::new(Normal::new(0.0, 1.0).unwrap())),
        ("gamma 2.5", Box::new(Gamma::new(2.5, 1.0).unwrap())),
        ("beta 2.5 1.5", Box::new(Beta::new(2.5, 1.5).unwrap())),
        ("expon", Box::new(Exponential::new(1.0).unwrap())),
        ("lognorm 0.5", Box::new(LogNormal::new(0.0, 0.5).unwrap())),
        ("t 5", Box::new(StudentT::new(5.0, 0.0, 1.0).unwrap())),
    ];
    for (name, dist) in cases {
        let w = refs.get(&format!("pinv {name}"));
        let (a, b) = dist.support();
        let center = w[1][0];
        let g = NumericalInversePolynomial::new(|x| dist.pdf(x), (a, b), center, 5, 1e-12).unwrap();
        // Only the density is used; the exact quantile is the reference.
        let err = u.iter().map(|&p| { let e = dist.ppf(p); (g.ppf(p) - e).abs() / e.abs().max(1.0) }).fold(0.0f64, f64::max);
        rows.push(vec![
            format!("`{name}`"),
            format!("{} / {}", g.n_intervals(), w[0][0]),
            format!("{:.1e} / {:.1e}", g.u_error(100_000), w[0][1]),
            format!("{err:.1e} / {:.1e}", w[0][2]),
        ]);
    }
    write("random", "smp234_pinv.md", &md_table(&["Distribution", "Intervals, library / SciPy", "Largest u-error, library / SciPy", "Largest quantile error (relative above 1), library / SciPy"], &rows));
}

/// The Kolmogorov-Smirnov distance of a sample from a distribution function.
fn ks(mut s: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
    s.sort_by(f64::total_cmp);
    let n = s.len() as f64;
    s.iter().enumerate().map(|(i, &x)| { let f = cdf(x); (f - i as f64 / n).abs().max((f - (i + 1) as f64 / n).abs()) }).fold(0.0, f64::max)
}

fn checks() {
    let n = 200_000usize;
    let critical = 1.628 / (n as f64).sqrt();
    let mut rng = UniformRNG::from_seed(234);
    let mut rows = Vec::new();
    let mut push = |name: &str, stat: f64, extra: String| rows.push(vec![name.to_string(), format!("{stat:.4}"), format!("{critical:.4}"), if stat < critical { "passes".into() } else { "**fails**".to_string() }, extra]);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let gamma = Gamma::new(3.0, 1.0).unwrap();
    let beta = Beta::new(2.0, 3.0).unwrap();
    let mut g = SimpleRatioUniforms::new(|x| (-0.5 * x * x).exp(), 0.0, (f64::NEG_INFINITY, f64::INFINITY)).unwrap();
    let s = g.rvs(n, &mut rng);
    push("simple ratio of uniforms, normal", ks(s, |x| normal.cdf(x)), format!("acceptance {:.0} %", 100.0 * g.acceptance_rate()));
    let mut g = SimpleRatioUniforms::new(|x| x * x * (-x).exp(), 2.0, (0.0, f64::INFINITY)).unwrap();
    let s = g.rvs(n, &mut rng);
    push("simple ratio of uniforms, gamma(3)", ks(s, |x| gamma.cdf(x)), format!("acceptance {:.0} %", 100.0 * g.acceptance_rate()));
    let mut g = SimpleRatioUniforms::new(|x| x * (1.0 - x) * (1.0 - x), 1.0 / 3.0, (0.0, 1.0)).unwrap();
    let s = g.rvs(n, &mut rng);
    push("simple ratio of uniforms, beta(2, 3)", ks(s, |x| beta.cdf(x)), format!("acceptance {:.0} %", 100.0 * g.acceptance_rate()));
    let p = NumericalInversePolynomial::new(|x| x * x * (-x).exp(), (0.0, f64::INFINITY), 2.0, 5, 1e-12).unwrap();
    push("polynomial inversion, gamma(3)", ks(p.rvs(n, &mut rng), |x| gamma.cdf(x)), format!("{} intervals", p.n_intervals()));
    let f = FastGeneratorInversion::new(|x| (-0.5 * x * x).exp(), (f64::NEG_INFINITY, f64::INFINITY), 0.0, 3.0, 2.0).unwrap();
    let shifted = Normal::new(3.0, 2.0).unwrap();
    push("fast generator inversion, normal(3, 2)", ks(f.rvs(n, &mut rng), |x| shifted.cdf(x)), format!("u-error {:.1e}", f.u_error(20_000)));
    write("random", "smp234_checks.md", &md_table(&["Sampler and distribution", "KS distance, 200,000 variates", "5 % critical value", "Test", "Set-up"], &rows));
}
