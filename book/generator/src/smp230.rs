//! The tables for release 2.30.0 (random chapter): numerical inversion of a distribution function
//! against SciPy's `NumericalInverseHermite`, and goodness-of-fit checks of the samplers.

use crate::refs::Refs;
use crate::spectral::md_table;
use crate::write;
use lib_jsl_random::sampling::{DiscreteAliasUrn, DiscreteGuideTable, NumericalInverseHermite, TransformedDensityRejection, rvs_ratio_uniforms};
use lib_jsl_random::uniform_generator::UniformRNG;
use lib_jsl_statistics::distributions::{Beta, ChiSquared, ContinuousDistribution, Exponential, Gamma, LogNormal, Normal, Poisson, DiscreteDistribution};

pub fn generate() {
    let refs = Refs::parse(include_str!("../data/smp230_reference.txt"));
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
    ];
    for (name, dist) in cases {
        let w = refs.get(&format!("hinv {name}"));
        let (a, b) = dist.support();
        let center = w[1][0];
        let h = NumericalInverseHermite::new(|x| dist.cdf(x), |x| dist.pdf(x), (a, b), center, 1e-12).unwrap();
        let err = u.iter().map(|&p| { let e = dist.ppf(p); (h.ppf(p) - e).abs() / e.abs().max(1.0) }).fold(0.0f64, f64::max);
        rows.push(vec![
            format!("`{name}`"),
            format!("{} / {}", h.n_intervals(), w[0][0]),
            format!("{:.1e} / {:.1e}", h.u_error(100_000), w[0][1]),
            format!("{err:.1e} / {:.1e}", w[0][2]),
        ]);
    }
    write("random", "smp230_hinv.md", &md_table(&["Distribution", "Intervals, library / SciPy", "Largest u-error, library / SciPy", "Largest quantile error (relative above 1), library / SciPy"], &rows));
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
    let mut rng = UniformRNG::from_seed(230);
    let mut rows = Vec::new();
    let mut push = |name: &str, stat: f64, extra: String| rows.push(vec![name.to_string(), format!("{stat:.4}"), format!("{critical:.4}"), if stat < critical { "passes".into() } else { "**fails**".to_string() }, extra]);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut t = TransformedDensityRejection::new(|x| (-0.5 * x * x).exp(), |x| -x * (-0.5 * x * x).exp(), (f64::NEG_INFINITY, f64::INFINITY), 0.0).unwrap();
    let s = t.rvs(n, &mut rng);
    push("transformed density rejection, normal", ks(s, |x| normal.cdf(x)), format!("{} construction points", t.n_points()));
    let gamma = Gamma::new(3.0, 1.0).unwrap();
    let mut t = TransformedDensityRejection::new(|x| x * x * (-x).exp(), |x| (2.0 * x - x * x) * (-x).exp(), (0.0, f64::INFINITY), 2.0).unwrap();
    let s = t.rvs(n, &mut rng);
    push("transformed density rejection, gamma(3)", ks(s, |x| gamma.cdf(x)), format!("{} construction points", t.n_points()));
    let beta = Beta::new(2.0, 3.0).unwrap();
    let mut t = TransformedDensityRejection::new(|x| x * (1.0 - x) * (1.0 - x), |x| (1.0 - x) * (1.0 - 3.0 * x), (0.0, 1.0), 0.3).unwrap();
    let s = t.rvs(n, &mut rng);
    push("transformed density rejection, beta(2, 3)", ks(s, |x| beta.cdf(x)), format!("{} construction points", t.n_points()));
    let h = NumericalInverseHermite::new(|x| gamma.cdf(x), |x| gamma.pdf(x), (0.0, f64::INFINITY), 2.5, 1e-12).unwrap();
    push("Hermite inversion, gamma(3)", ks(h.rvs(n, &mut rng), |x| gamma.cdf(x)), format!("{} intervals", h.n_intervals()));
    let b = (2.0 / std::f64::consts::E).sqrt();
    let s = rvs_ratio_uniforms(|x| (-0.5 * x * x).exp(), 1.0, -b, b, 0.0, n, &mut rng).unwrap();
    push("ratio of uniforms, normal", ks(s, |x| normal.cdf(x)), "acceptance ≈ 73 %".into());
    write("random", "smp230_continuous.md", &md_table(&["Sampler and distribution", "KS distance, 200,000 variates", "5 % critical value", "Test", "Set-up"], &rows));

    // Discrete: chi-square tests on a truncated Poisson(5).
    let p = Poisson::new(5.0).unwrap();
    let pmf: Vec<f64> = (0..=20).map(|k| p.pmf(k)).collect();
    let total: f64 = pmf.iter().sum();
    let mut rows = Vec::new();
    for (name, sample) in [("alias method", DiscreteAliasUrn::new(&pmf).unwrap().rvs(n, &mut rng)), ("guide table", DiscreteGuideTable::new(&pmf, 1.0).unwrap().rvs(n, &mut rng))] {
        let mut counts = vec![0.0f64; pmf.len()];
        sample.iter().for_each(|&k| counts[k] += 1.0);
        let chi2: f64 = counts.iter().zip(&pmf).map(|(&c, &q)| { let e = n as f64 * q / total; (c - e).powi(2) / e }).sum();
        let df = (pmf.len() - 1) as f64;
        let pvalue = 1.0 - ChiSquared::new(df).unwrap().cdf(chi2);
        rows.push(vec![name.to_string(), format!("{chi2:.1}"), format!("{df}"), format!("{pvalue:.2}")]);
    }
    write("random", "smp230_discrete.md", &md_table(&["Sampler (Poisson(5) truncated at 20)", "Chi-square statistic", "Degrees of freedom", "p-value"], &rows));
}
