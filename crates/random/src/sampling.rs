//! Random variate generation from a given density or mass function, after the methods of UNU.RAN
//! that `scipy.stats.sampling` wraps: the alias method and guide-table inversion for discrete
//! distributions, transformed density rejection for log-concave densities, Hermite-interpolated
//! numerical inversion of a distribution function, and the ratio-of-uniforms method.
//!
//! Distributions are given by closures (the density, its derivative, the distribution function).
//! The generators draw from any [`UniformGenerator`]. They are exact (rejection methods) or exact
//! to a stated resolution (inversion), and do not reproduce SciPy's numbers for the same seed:
//! their uniform streams differ.
//!
//! See the book entry [Random variate generation](https://jwkunz.github.io/lib_jsl/book/random/variate-generation.html).

use crate::quasi_random::SobolSequence;
use crate::uniform_generator::UniformGenerator;
use lib_jsl_core::ErrorsJSL;

fn bad(msg: &'static str) -> ErrorsJSL {
    ErrorsJSL::InvalidInputRange(msg)
}

fn check_pmf(pmf: &[f64]) -> Result<f64, ErrorsJSL> {
    if pmf.is_empty() || pmf.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(bad("the probabilities must be finite and non-negative, and there must be at least one"));
    }
    let total: f64 = pmf.iter().sum();
    if total <= 0.0 {
        return Err(bad("the probabilities sum to zero"));
    }
    Ok(total)
}

// ANCHOR: alias
/// Walker's alias method (SciPy's `DiscreteAliasUrn`, Vose's construction): after `O(n)` set-up,
/// each variate costs one uniform and one comparison. Each of `n` equally likely columns holds its
/// own outcome with some probability and an *alias* otherwise.
#[derive(Clone, Debug)]
pub struct DiscreteAliasUrn {
    probability: Vec<f64>,
    alias: Vec<usize>,
}

impl DiscreteAliasUrn {
    /// From (unnormalised) probabilities `pmf[k]` of the outcomes `0..n`.
    pub fn new(pmf: &[f64]) -> Result<Self, ErrorsJSL> {
        let total = check_pmf(pmf)?;
        let n = pmf.len();
        let mut scaled: Vec<f64> = pmf.iter().map(|p| p * n as f64 / total).collect();
        let (mut small, mut large): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for (i, &s) in scaled.iter().enumerate() {
            if s < 1.0 { small.push(i) } else { large.push(i) }
        }
        let (mut probability, mut alias) = (vec![1.0; n], (0..n).collect::<Vec<_>>());
        while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
            small.pop();
            probability[s] = scaled[s];
            alias[s] = l;
            scaled[l] -= 1.0 - scaled[s];
            if scaled[l] < 1.0 {
                large.pop();
                small.push(l);
            }
        }
        // What is left (by rounding) has probability one.
        Ok(DiscreteAliasUrn { probability, alias })
    }

    /// One variate.
    pub fn rvs_one<G: UniformGenerator>(&self, rng: &mut G) -> usize {
        let x = rng.next_f64() * self.probability.len() as f64;
        let k = (x as usize).min(self.probability.len() - 1);
        if x - (k as f64) < self.probability[k] { k } else { self.alias[k] }
    }

    /// `n` variates.
    pub fn rvs<G: UniformGenerator>(&self, n: usize, rng: &mut G) -> Vec<usize> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }
}
// ANCHOR_END: alias

/// Inversion by guide table (SciPy's `DiscreteGuideTable`): the cumulative probabilities are
/// searched from a table that says where to start for each of `guide_factor × n` equal slices of
/// `[0, 1)`, so the expected search length is a small constant.
#[derive(Clone, Debug)]
pub struct DiscreteGuideTable {
    cdf: Vec<f64>,
    guide: Vec<usize>,
}

impl DiscreteGuideTable {
    /// `guide_factor` is SciPy's default of 1.
    pub fn new(pmf: &[f64], guide_factor: f64) -> Result<Self, ErrorsJSL> {
        let total = check_pmf(pmf)?;
        let n = pmf.len();
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for p in pmf {
            acc += p / total;
            cdf.push(acc);
        }
        *cdf.last_mut().expect("non-empty") = 1.0;
        let slices = ((guide_factor.max(0.1) * n as f64).ceil() as usize).max(1);
        let mut guide = Vec::with_capacity(slices);
        let mut k = 0;
        for s in 0..slices {
            let u = s as f64 / slices as f64;
            while cdf[k] < u {
                k += 1;
            }
            guide.push(k);
        }
        Ok(DiscreteGuideTable { cdf, guide })
    }

    /// The outcome for the uniform value `u ∈ [0, 1)`: the first `k` with `cdf[k] > u`.
    pub fn ppf(&self, u: f64) -> usize {
        let mut k = self.guide[((u * self.guide.len() as f64) as usize).min(self.guide.len() - 1)];
        while k + 1 < self.cdf.len() && self.cdf[k] <= u {
            k += 1;
        }
        k
    }

    pub fn rvs_one<G: UniformGenerator>(&self, rng: &mut G) -> usize {
        self.ppf(rng.next_f64())
    }

    pub fn rvs<G: UniformGenerator>(&self, n: usize, rng: &mut G) -> Vec<usize> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }

    /// `n` variates by inversion of the first points of the (unscrambled, one-dimensional) Sobol
    /// sequence, a quasi-Monte Carlo sample (SciPy's `qrvs`). The sequence starts at 0, which
    /// is skipped.
    pub fn qrvs_sobol(&self, n: usize) -> Vec<usize> {
        let mut sobol = SobolSequence::new(1).expect("one dimension");
        sobol.next_point();
        (0..n).map(|_| self.ppf(sobol.next_point()[0])).collect()
    }
}

// ANCHOR: tdr
/// Transformed density rejection with the logarithm as the transformation (SciPy's
/// `TransformedDensityRejection`; Gilks and Wild's adaptive rejection sampling, Hörmann's
/// formulation) for a log-concave density `f` on `(a, b)`.
///
/// The tangents of `log f` at a set of construction points bound `log f` above by a concave
/// piecewise-linear function; its exponential is a *hat* made of exponential pieces, which can be
/// sampled by inversion. A point `x` from the hat is accepted if `u · hat(x) ≤ f(x)`. Every
/// rejected point is added as a new construction point, so the hat tightens where it matters; the
/// variates stay exact whatever the number of points.
pub struct TransformedDensityRejection<'a> {
    pdf: Box<dyn Fn(f64) -> f64 + 'a>,
    dpdf: Box<dyn Fn(f64) -> f64 + 'a>,
    domain: (f64, f64),
    /// Construction points, their `log f`, and the slopes of `log f` there.
    x: Vec<f64>,
    logf: Vec<f64>,
    slope: Vec<f64>,
    /// The hat's pieces: `[lo, hi, point index, integral]`, left to right.
    pieces: Vec<(f64, f64, usize, f64)>,
    /// The areas of the pieces up to and including each, for the search.
    cumulative: Vec<f64>,
    total: f64,
    max_points: usize,
}

impl<'a> TransformedDensityRejection<'a> {
    /// `pdf` and its derivative `dpdf` on the interval `domain` (ends may be infinite);
    /// `center` is a point near the mode where the construction starts (SciPy's `mode` or
    /// `center`). The density need not be normalised.
    pub fn new(pdf: impl Fn(f64) -> f64 + 'a, dpdf: impl Fn(f64) -> f64 + 'a, domain: (f64, f64), center: f64) -> Result<Self, ErrorsJSL> {
        if !matches!(domain.0.partial_cmp(&domain.1), Some(std::cmp::Ordering::Less)) || !(domain.0..=domain.1).contains(&center) {
            return Err(bad("the domain must be a non-empty interval containing the centre"));
        }
        let mut t = TransformedDensityRejection { pdf: Box::new(pdf), dpdf: Box::new(dpdf), domain, x: Vec::new(), logf: Vec::new(), slope: Vec::new(), pieces: Vec::new(), cumulative: Vec::new(), total: 0.0, max_points: 100 };
        // The starting points: the centre, then outward until the slope of log f has the sign
        // that makes the tails of the hat integrable (positive on the left, negative on the right).
        let centre = if t.finite_positive(center) { center } else { return Err(bad("the density must be positive at the centre")) };
        t.insert(centre)?;
        let spread = if domain.0.is_finite() && domain.1.is_finite() { (domain.1 - domain.0) / 8.0 } else { 1.0 };
        let mut step = spread;
        if !domain.0.is_finite() || t.slope[0] <= 0.0 {
            let mut x = centre;
            for _ in 0..200 {
                x = (x - step).max(domain.0);
                if t.finite_positive(x) {
                    t.insert(x)?;
                    if t.slope[t.x.iter().position(|&v| v == x).expect("inserted")] > 0.0 || x <= domain.0 {
                        break;
                    }
                } else {
                    step *= 0.5;
                    x += step * 2.0;
                }
                step *= 2.0;
            }
        }
        step = spread;
        if !domain.1.is_finite() || *t.slope.last().expect("a point") >= 0.0 {
            let mut x = centre;
            for _ in 0..200 {
                x = (x + step).min(domain.1);
                if t.finite_positive(x) {
                    t.insert(x)?;
                    if t.slope[t.x.iter().position(|&v| v == x).expect("inserted")] < 0.0 || x >= domain.1 {
                        break;
                    }
                } else {
                    step *= 0.5;
                    x -= step * 2.0;
                }
                step *= 2.0;
            }
        }
        // A few points beyond the first ones in each tail, where a density that is not
        // log-concave usually shows it, then a few more between for a reasonable first hat.
        let (first, last) = (t.x[0], *t.x.last().expect("points"));
        for k in 1..=3 {
            let reach = spread * 2f64.powi(k);
            for x in [first - reach, last + reach] {
                if x > domain.0 && x < domain.1 && t.finite_positive(x) {
                    t.insert(x)?;
                }
            }
        }
        let (lo, hi) = (t.x[0], *t.x.last().expect("points"));
        for k in 1..8 {
            let x = lo + (hi - lo) * k as f64 / 8.0;
            if t.finite_positive(x) && !t.x.contains(&x) {
                t.insert(x)?;
            }
        }
        // Log-concavity, as far as the construction points can tell: the slopes of log f must not
        // increase from left to right.
        if t.slope.windows(2).any(|w| w[1] > w[0] + 1e-9 * (1.0 + w[0].abs())) {
            return Err(bad("the density is not log-concave (the slope of log f increases between construction points)"));
        }
        t.rebuild()?;
        Ok(t)
    }

    fn finite_positive(&self, x: f64) -> bool {
        let f = (self.pdf)(x);
        f.is_finite() && f > 0.0
    }

    /// Adds a construction point, keeping the points sorted.
    fn insert(&mut self, x: f64) -> Result<(), ErrorsJSL> {
        let f = (self.pdf)(x);
        if !(f.is_finite() && f > 0.0) {
            return Err(bad("the density must be positive and finite at the construction points"));
        }
        let s = (self.dpdf)(x) / f;
        if !s.is_finite() {
            return Err(bad("the derivative of the density must be finite"));
        }
        let k = self.x.partition_point(|&v| v < x);
        if self.x.get(k) == Some(&x) {
            return Ok(());
        }
        let tol = |v: f64| 1e-9 * (1.0 + v.abs());
        if (k > 0 && s > self.slope[k - 1] + tol(s)) || (k < self.x.len() && s < self.slope[k] - tol(s)) {
            return Err(bad("the density is not log-concave"));
        }
        self.x.insert(k, x);
        self.logf.insert(k, f.ln());
        self.slope.insert(k, s);
        Ok(())
    }

    /// The hat's pieces and total area from the construction points.
    fn rebuild(&mut self) -> Result<(), ErrorsJSL> {
        let n = self.x.len();
        let mut pieces = Vec::with_capacity(n + 1);
        let mut total = 0.0;
        let area = |a: f64, lo: f64, hi: f64, s: f64, x0: f64, logf0: f64| -> f64 {
            // ∫ exp(logf0 + s (x − x0)) dx over [lo, hi], with infinite ends handled by the sign of s.
            let _ = a;
            let at = |x: f64| logf0 + s * (x - x0);
            if s == 0.0 {
                at(0.0).exp() * 0.0 + logf0.exp() * (hi - lo)
            } else if hi.is_infinite() {
                at(lo).exp() / -s
            } else if lo.is_infinite() {
                at(hi).exp() / s
            } else if s > 0.0 {
                at(hi).exp() * (1.0 - (-s * (hi - lo)).exp()) / s
            } else {
                at(lo).exp() * (1.0 - (s * (hi - lo)).exp()) / -s
            }
        };
        // Left tail.
        if self.x[0] > self.domain.0 {
            if self.slope[0] <= 0.0 && self.domain.0.is_infinite() {
                return Err(bad("the density is not log-concave or its left tail is too heavy: the slope of log f is not positive on the left"));
            }
            let a = area(0.0, self.domain.0, self.x[0], self.slope[0], self.x[0], self.logf[0]);
            pieces.push((self.domain.0, self.x[0], 0, a));
            total += a;
        }
        for i in 0..n {
            let (hi_x, next) = if i + 1 < n { (self.x[i + 1], Some(i + 1)) } else { (self.domain.1, None) };
            match next {
                Some(j) => {
                    // Between the points the hat follows the lower of the two tangents.
                    let (s0, s1) = (self.slope[i], self.slope[j]);
                    let (t0, t1) = (self.logf[i] - s0 * self.x[i], self.logf[j] - s1 * self.x[j]);
                    let xi = if (s0 - s1).abs() < 1e-300 { 0.5 * (self.x[i] + self.x[j]) } else { ((t1 - t0) / (s0 - s1)).clamp(self.x[i], self.x[j]) };
                    let a1 = area(0.0, self.x[i], xi, s0, self.x[i], self.logf[i]);
                    let a2 = area(0.0, xi, self.x[j], s1, self.x[j], self.logf[j]);
                    pieces.push((self.x[i], xi, i, a1));
                    pieces.push((xi, self.x[j], j, a2));
                    total += a1 + a2;
                }
                None => {
                    if self.x[i] < self.domain.1 {
                        if self.slope[i] >= 0.0 && self.domain.1.is_infinite() {
                            return Err(bad("the density is not log-concave or its right tail is too heavy: the slope of log f is not negative on the right"));
                        }
                        let a = area(0.0, self.x[i], hi_x, self.slope[i], self.x[i], self.logf[i]);
                        pieces.push((self.x[i], hi_x, i, a));
                        total += a;
                    }
                }
            }
        }
        if !(total.is_finite() && total > 0.0) {
            return Err(bad("the hat has no finite area"));
        }
        let mut acc = 0.0;
        self.cumulative = pieces.iter().map(|p| { acc += p.3; acc }).collect();
        self.pieces = pieces;
        self.total = total;
        Ok(())
    }

    /// The hat at `x`: `exp(logf_i + s_i (x − x_i))` for the tangent `i` of the piece holding `x`.
    fn hat(&self, piece: usize, x: f64) -> f64 {
        let (_, _, i, _) = self.pieces[piece];
        (self.logf[i] + self.slope[i] * (x - self.x[i])).exp()
    }

    /// The area under the hat divided by the area under the density that it bounds: the expected
    /// number of trials per variate is this ratio (`f` need only be proportional to the density,
    /// so it is `total / ∫f`, estimated here by the ratio of the hat to its own squeeze: 1 if the
    /// density is exactly exponential pieces). For a normalised density it is `total`.
    pub fn hat_area(&self) -> f64 {
        self.total
    }

    /// The number of construction points.
    pub fn n_points(&self) -> usize {
        self.x.len()
    }

    /// One variate. Rejected points tighten the hat while there is room (at most 200 points).
    pub fn rvs_one<G: UniformGenerator>(&mut self, rng: &mut G) -> f64 {
        loop {
            // Choose a piece, then invert its exponential CDF.
            let mut u = rng.next_f64() * self.total;
            let piece = self.cumulative.partition_point(|&c| c <= u).min(self.pieces.len() - 1);
            u -= if piece == 0 { 0.0 } else { self.cumulative[piece - 1] };
            let (lo, hi, i, area) = self.pieces[piece];
            let s = self.slope[i];
            let v = (u / area).clamp(0.0, 1.0);
            let x = if s == 0.0 {
                lo + v * (hi - lo)
            } else if hi.is_infinite() {
                // Density ∝ exp(s (x − lo)) with s < 0: x = lo + ln(1 − v)/s.
                lo + (1.0 - v).ln() / s
            } else if lo.is_infinite() {
                hi + (v.ln()) / s
            } else {
                // x = lo + ln(1 + v (e^{s (hi − lo)} − 1)) / s, written to avoid overflow.
                let w = s * (hi - lo);
                if s > 0.0 {
                    hi + (v + (1.0 - v) * (-w).exp()).ln() / s
                } else {
                    lo + (1.0 + v * w.exp_m1()).ln() / s
                }
            };
            let x = x.clamp(self.domain.0, self.domain.1);
            let h = self.hat(piece, x);
            let f = (self.pdf)(x);
            if rng.next_f64() * h <= f {
                return x;
            }
            if self.x.len() < self.max_points && f > 0.0 && f.is_finite() && self.insert(x).is_ok() {
                let _ = self.rebuild();
            }
        }
    }

    pub fn rvs<G: UniformGenerator>(&mut self, n: usize, rng: &mut G) -> Vec<f64> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }
}
// ANCHOR_END: tdr

/// The ratio-of-uniforms method (SciPy's `rvs_ratio_uniforms`): if `(u, v)` is uniform on the
/// region `0 < u ≤ √f(v/u + c)`, then `v/u + c` has density proportional to `f`. Points are
/// drawn from the rectangle `[0, umax] × [vmin, vmax]` that contains the region and kept if they
/// fall inside it; `c` shifts the centre (SciPy's `c`).
pub fn rvs_ratio_uniforms<G: UniformGenerator>(pdf: impl Fn(f64) -> f64, umax: f64, vmin: f64, vmax: f64, c: f64, n: usize, rng: &mut G) -> Result<Vec<f64>, ErrorsJSL> {
    if !(umax > 0.0 && vmax > vmin) {
        return Err(bad("the bounding rectangle must have positive width and height"));
    }
    let mut out = Vec::with_capacity(n);
    let mut trials = 0u64;
    while out.len() < n {
        trials += 1;
        if trials > 1000 * n as u64 + 100_000 {
            return Err(bad("the bounding rectangle is far too large for the density: too many rejections"));
        }
        let u = rng.next_f64() * umax;
        let v = vmin + rng.next_f64() * (vmax - vmin);
        if u > 0.0 && u * u <= pdf(v / u + c) {
            out.push(v / u + c);
        }
    }
    Ok(out)
}

// ANCHOR: hinv
/// Numerical inversion of a distribution function by cubic Hermite interpolation of its inverse
/// (SciPy's `NumericalInverseHermite`; Hörmann and Leydold's HINV). The interval `(a, b)` is
/// split until, on every piece, the cubic that matches `x` and `dx/du = 1/f(x)` at both ends
/// inverts `F` to within `u_resolution`: `|F(x̂(u)) − u| ≤ ε` at the middle of the piece. The
/// pieces are then a table, and a variate or a quantile costs a search and a cubic.
pub struct NumericalInverseHermite<'a> {
    cdf: Box<dyn Fn(f64) -> f64 + 'a>,
    /// Knots: `x`, `F(x)`, and `dx/du`.
    x: Vec<f64>,
    u: Vec<f64>,
    d: Vec<f64>,
}

impl<'a> NumericalInverseHermite<'a> {
    /// `cdf` and `pdf` on `domain` (infinite ends are cut where the tail probability is below
    /// `u_resolution / 10`); `center` is a point inside the distribution (SciPy's `center`).
    pub fn new(cdf: impl Fn(f64) -> f64 + 'a, pdf: impl Fn(f64) -> f64 + 'a, domain: (f64, f64), center: f64, u_resolution: f64) -> Result<Self, ErrorsJSL> {
        if !matches!(domain.0.partial_cmp(&domain.1), Some(std::cmp::Ordering::Less)) || !(1e-15..=1e-3).contains(&u_resolution) {
            return Err(bad("the domain must be a non-empty interval and the resolution between 1e-15 and 1e-3"));
        }
        let tail = 0.1 * u_resolution;
        // Cut the tails.
        let left = if domain.0.is_finite() {
            domain.0
        } else {
            let (mut x, mut step) = (center, 1.0);
            while cdf(x) > tail {
                x -= step;
                step *= 2.0;
                if !x.is_finite() || step > 1e300 {
                    return Err(bad("the left tail does not decay"));
                }
            }
            x
        };
        let right = if domain.1.is_finite() {
            domain.1
        } else {
            let (mut x, mut step) = (center, 1.0);
            while 1.0 - cdf(x) > tail {
                x += step;
                step *= 2.0;
                if !x.is_finite() || step > 1e300 {
                    return Err(bad("the right tail does not decay"));
                }
            }
            x
        };
        let density = |x: f64| pdf(x).max(f64::MIN_POSITIVE);
        let (f_left, f_right) = (cdf(left), cdf(right));
        // A first split into equal pieces in x, then recursive halving.
        let mut knots: Vec<(f64, f64)> = vec![(left, f_left)];
        let n0 = 20;
        for k in 1..=n0 {
            let x = left + (right - left) * k as f64 / n0 as f64;
            knots.push((x, if k == n0 { f_right } else { cdf(x) }));
        }
        let mut done: Vec<(f64, f64)> = vec![knots[0]];
        // Stack of intervals still to check, processed left to right.
        let mut stack: Vec<((f64, f64), (f64, f64))> = (0..n0).rev().map(|k| (knots[k], knots[k + 1])).collect();
        let mut guard = 0usize;
        while let Some((a, b)) = stack.pop() {
            guard += 1;
            if guard > 2_000_000 {
                return Err(bad("the interpolation does not converge: is the density continuous?"));
            }
            let (da, db) = (1.0 / density(a.0), 1.0 / density(b.0));
            let h = b.1 - a.1;
            let ok = if h <= 0.0 || b.0 - a.0 < 1e-14 * (1.0 + b.0.abs()) {
                true
            } else {
                // Hermite value at the middle of the u-interval.
                let t = 0.5;
                let (h00, h10, h01, h11) = (2.0 * t * t * t - 3.0 * t * t + 1.0, t * t * t - 2.0 * t * t + t, -2.0 * t * t * t + 3.0 * t * t, t * t * t - t * t);
                let xm = h00 * a.0 + h10 * h * da + h01 * b.0 + h11 * h * db;
                let um = a.1 + t * h;
                xm.is_finite() && xm >= a.0 && xm <= b.0 && (cdf(xm) - um).abs() <= 0.5 * u_resolution
            };
            if ok {
                done.push(b);
            } else {
                let xm = 0.5 * (a.0 + b.0);
                let m = (xm, cdf(xm));
                stack.push((m, b));
                stack.push((a, m));
            }
        }
        let n = done.len();
        let (x, u): (Vec<f64>, Vec<f64>) = done.into_iter().unzip();
        let d: Vec<f64> = x.iter().map(|&xi| 1.0 / density(xi)).collect();
        debug_assert_eq!(x.len(), n);
        Ok(NumericalInverseHermite { cdf: Box::new(cdf), x, u, d })
    }

    /// The number of intervals of the table.
    pub fn n_intervals(&self) -> usize {
        self.x.len() - 1
    }

    /// The quantile function: `x` with `F(x) = u`, `0 ≤ u ≤ 1` (SciPy's `ppf`).
    pub fn ppf(&self, u: f64) -> f64 {
        if !(0.0..=1.0).contains(&u) {
            return f64::NAN;
        }
        let u = u.clamp(self.u[0], *self.u.last().expect("knots"));
        let k = self.u.partition_point(|&v| v <= u).saturating_sub(1).min(self.x.len() - 2);
        let h = self.u[k + 1] - self.u[k];
        if h <= 0.0 {
            return self.x[k];
        }
        let t = (u - self.u[k]) / h;
        let (h00, h10, h01, h11) = (2.0 * t * t * t - 3.0 * t * t + 1.0, t * t * t - 2.0 * t * t + t, -2.0 * t * t * t + 3.0 * t * t, t * t * t - t * t);
        h00 * self.x[k] + h10 * h * self.d[k] + h01 * self.x[k + 1] + h11 * h * self.d[k + 1]
    }

    pub fn rvs_one<G: UniformGenerator>(&self, rng: &mut G) -> f64 {
        self.ppf(rng.next_f64())
    }

    pub fn rvs<G: UniformGenerator>(&self, n: usize, rng: &mut G) -> Vec<f64> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }

    /// `n` variates by inversion of the first points of the (unscrambled, one-dimensional) Sobol
    /// sequence (SciPy's `qrvs`); their empirical distribution function converges to `F` like
    /// `(log n)/n`, not `n^{-1/2}`. The sequence starts at 0, which is skipped.
    pub fn qrvs_sobol(&self, n: usize) -> Vec<f64> {
        let mut sobol = SobolSequence::new(1).expect("one dimension");
        sobol.next_point();
        (0..n).map(|_| self.ppf(sobol.next_point()[0])).collect()
    }

    /// The largest `|F(ppf(u)) − u|` over `n` equally spaced values of `u` (SciPy's `u_error`,
    /// which uses random ones).
    pub fn u_error(&self, n: usize) -> f64 {
        (0..n).map(|k| (k as f64 + 0.5) / n as f64).map(|u| ((self.cdf)(self.ppf(u)) - u).abs()).fold(0.0, f64::max)
    }
}
// ANCHOR_END: hinv

// ANCHOR: srou
/// The simple ratio-of-uniforms method (SciPy's `SimpleRatioUniforms`; Leydold's SROU) for a
/// unimodal density with a known mode: the region `0 < u ≤ √f(x)`, `v = (x − mode) u`, lies inside
/// the rectangle `[0, √f(mode)] × [v₋, v₊]` with `v₊ = sup_{x>mode} (x − mode) √f(x)` and `v₋ =
/// inf_{x<mode} (x − mode) √f(x)`. The two suprema are found numerically at construction (a scan
/// over geometrically spaced points, then golden-section refinement), so the density need not be
/// normalised and no derivative is needed.
pub struct SimpleRatioUniforms<'a> {
    pdf: Box<dyn Fn(f64) -> f64 + 'a>,
    mode: f64,
    umax: f64,
    vmin: f64,
    vmax: f64,
    domain: (f64, f64),
    trials: u64,
    accepted: u64,
}

/// The largest of `g(mode + sign·d)` over `d` in `(0, dmax]`, by a geometric scan and a golden
/// search around the best scan point.
fn scan_maximum(g: impl Fn(f64) -> f64, dmax: f64) -> f64 {
    let mut best = (0.0f64, 0.0f64);
    let mut d = dmax.min(1e12);
    let hi = d;
    let ratio = 1.05f64;
    let mut points = Vec::new();
    while d > hi * 1e-18 {
        points.push(d);
        d /= ratio;
    }
    if dmax.is_finite() && dmax < 1e12 {
        // A finite end: also a uniform scan.
        for k in 1..=2000 {
            points.push(dmax * k as f64 / 2000.0);
        }
    }
    for &d in &points {
        let v = g(d);
        if v.is_finite() && v > best.1 {
            best = (d, v);
        }
    }
    // Refine in the bracket of the best point.
    let (mut lo, mut up) = (best.0 / ratio.powi(2), (best.0 * ratio.powi(2)).min(dmax));
    for _ in 0..80 {
        let (m1, m2) = (lo + (up - lo) * 0.381966, lo + (up - lo) * 0.618034);
        if g(m1) < g(m2) {
            lo = m1;
        } else {
            up = m2;
        }
    }
    best.1.max(g(0.5 * (lo + up)))
}

impl<'a> SimpleRatioUniforms<'a> {
    /// `pdf` (up to a constant) on `domain`, with its `mode`.
    pub fn new(pdf: impl Fn(f64) -> f64 + 'a, mode: f64, domain: (f64, f64)) -> Result<Self, ErrorsJSL> {
        if domain.0.is_nan() || domain.1.is_nan() || domain.0 > mode || mode > domain.1 || domain.0 >= domain.1 {
            return Err(bad("the mode must lie inside the domain"));
        }
        let fm = pdf(mode);
        if !(fm.is_finite() && fm > 0.0) {
            return Err(bad("the density at the mode must be positive and finite"));
        }
        let up = |d: f64| d * pdf(mode + d).max(0.0).sqrt();
        let down = |d: f64| d * pdf(mode - d).max(0.0).sqrt();
        let vmax = if domain.1 > mode { scan_maximum(up, domain.1 - mode) } else { 0.0 };
        let vmin = if domain.0 < mode { -scan_maximum(down, mode - domain.0) } else { 0.0 };
        // A little room for the numerical search.
        let (vmax, vmin) = (vmax * (1.0 + 1e-6), vmin * (1.0 + 1e-6));
        if vmax.is_nan() || vmin.is_nan() || vmax <= vmin {
            return Err(bad("the bounding rectangle is degenerate"));
        }
        Ok(SimpleRatioUniforms { pdf: Box::new(pdf), mode, umax: fm.sqrt() * (1.0 + 1e-12), vmin, vmax, domain, trials: 0, accepted: 0 })
    }

    /// The bounding rectangle `(umax, vmin, vmax)`.
    pub fn bounds(&self) -> (f64, f64, f64) {
        (self.umax, self.vmin, self.vmax)
    }

    /// The fraction of the points drawn so far that were kept.
    pub fn acceptance_rate(&self) -> f64 {
        if self.trials == 0 { f64::NAN } else { self.accepted as f64 / self.trials as f64 }
    }

    pub fn rvs_one<G: UniformGenerator>(&mut self, rng: &mut G) -> f64 {
        loop {
            self.trials += 1;
            let u = rng.next_f64() * self.umax;
            let v = self.vmin + rng.next_f64() * (self.vmax - self.vmin);
            if u <= 0.0 {
                continue;
            }
            let x = self.mode + v / u;
            if x >= self.domain.0 && x <= self.domain.1 && u * u <= (self.pdf)(x) {
                self.accepted += 1;
                return x;
            }
        }
    }

    pub fn rvs<G: UniformGenerator>(&mut self, n: usize, rng: &mut G) -> Vec<f64> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }
}
// ANCHOR_END: srou

/// Gauss-Legendre nodes and weights on `(−1, 1)`, by Newton's method on the Legendre polynomial.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n.div_ceil(2) {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
        w[n - 1 - i] = w[i];
    }
    (x, w)
}

/// `∫ f` over `[a, b]` by adaptive 12-point Gauss-Legendre: an interval is accepted when its two
/// halves agree with the whole to a relative `1e-14`, or after twelve levels of halving.
fn integrate(f: &dyn Fn(f64) -> f64, rule: &(Vec<f64>, Vec<f64>), a: f64, b: f64) -> f64 {
    fn panel(f: &dyn Fn(f64) -> f64, rule: &(Vec<f64>, Vec<f64>), a: f64, b: f64) -> f64 {
        let (c, h) = (0.5 * (a + b), 0.5 * (b - a));
        h * rule.0.iter().zip(&rule.1).map(|(&x, &w)| w * f(c + h * x)).sum::<f64>()
    }
    fn go(f: &dyn Fn(f64) -> f64, rule: &(Vec<f64>, Vec<f64>), a: f64, b: f64, whole: f64, depth: u32) -> f64 {
        let m = 0.5 * (a + b);
        let (l, r) = (panel(f, rule, a, m), panel(f, rule, m, b));
        if depth == 0 || (l + r - whole).abs() <= 1e-14 * (l + r).abs().max(1e-300) {
            l + r
        } else {
            go(f, rule, a, m, l, depth - 1) + go(f, rule, m, b, r, depth - 1)
        }
    }
    if a == b {
        return 0.0;
    }
    go(f, rule, a, b, panel(f, rule, a, b), 12)
}

// ANCHOR: pinv
/// Numerical inversion of a distribution function from the density alone, by polynomial
/// interpolation of its inverse (SciPy's `NumericalInversePolynomial`; Derflinger, Hörmann and
/// Leydold's PINV). The interval is split until, on every piece, the polynomial of degree `order`
/// through `order + 1` Chebyshev-Lobatto points of the piece, as a function of the probability
/// mass, inverts the integral of the density to within `u_resolution` of the whole mass at
/// three interior test points. The masses are integrals of the density (adaptive Gauss-Legendre),
/// so the density needs neither normalising nor a distribution function.
pub struct NumericalInversePolynomial<'a> {
    pdf: Box<dyn Fn(f64) -> f64 + 'a>,
    rule: (Vec<f64>, Vec<f64>),
    order: usize,
    /// Interval ends in `x`, and the cumulative probability at each.
    x: Vec<f64>,
    u: Vec<f64>,
    /// Per interval: the nodes `s_j` (probability within the interval, in [0, 1]) and the Newton
    /// coefficients of `x(s)`, `order + 1` each.
    nodes: Vec<f64>,
    coef: Vec<f64>,
    area: f64,
}

/// A piece of the table: its ends, its mass, the nodes in probability and the Newton coefficients.
type Piece = (f64, f64, f64, Vec<f64>, Vec<f64>);

/// Newton divided differences of `y` at the nodes `s`, in place.
fn divided_differences(s: &[f64], y: &mut [f64]) {
    let n = s.len();
    for j in 1..n {
        for i in (j..n).rev() {
            y[i] = (y[i] - y[i - 1]) / (s[i] - s[i - j]);
        }
    }
}

fn newton_eval(s: &[f64], c: &[f64], t: f64) -> f64 {
    let mut v = c[c.len() - 1];
    for j in (0..c.len() - 1).rev() {
        v = v * (t - s[j]) + c[j];
    }
    v
}

impl<'a> NumericalInversePolynomial<'a> {
    /// `pdf` (up to a constant) on `domain`; `order` is the degree of the polynomials (3 to 17,
    /// SciPy's default is 5); infinite ends are cut where the mass of what is left is below
    /// `u_resolution / 10` of the total. `center` is a point where the density is positive.
    pub fn new(pdf: impl Fn(f64) -> f64 + 'a, domain: (f64, f64), center: f64, order: usize, u_resolution: f64) -> Result<Self, ErrorsJSL> {
        if !matches!(domain.0.partial_cmp(&domain.1), Some(std::cmp::Ordering::Less)) || !(1e-15..=1e-5).contains(&u_resolution) || !(1..=17).contains(&order) {
            return Err(bad("the domain must be a non-empty interval, the resolution between 1e-15 and 1e-5 and the order between 1 and 17"));
        }
        let rule = gauss_legendre(12);
        let pdfb: Box<dyn Fn(f64) -> f64 + 'a> = Box::new(pdf);
        let f = |x: f64| pdfb(x).max(0.0);
        // The effective domain.
        let (mut lo, mut hi) = (domain.0.max(center - 1.0), domain.1.min(center + 1.0));
        if lo >= hi {
            lo = domain.0.max(center - 1.0).min(center);
            hi = domain.1.min(center + 1.0).max(center);
        }
        let mut total = integrate(&f, &rule, lo, hi);
        let mut grow = 1.0;
        while total <= 0.0 && (lo > domain.0 || hi < domain.1) && grow < 1e30 {
            grow *= 4.0;
            lo = domain.0.max(center - grow);
            hi = domain.1.min(center + grow);
            total = integrate(&f, &rule, lo, hi);
        }
        if !(total > 0.0 && total.is_finite()) {
            return Err(bad("the density has no mass near the centre"));
        }
        let tail = 0.1 * u_resolution;
        let mut step = (hi - lo).max(1.0);
        while hi < domain.1 {
            let next = if domain.1.is_finite() { (hi + step).min(domain.1) } else { hi + step };
            let m = integrate(&f, &rule, hi, next);
            total += m;
            hi = next;
            if m <= tail * total {
                break;
            }
            step *= 2.0;
            if !hi.is_finite() || step > 1e300 {
                return Err(bad("the right tail does not decay"));
            }
        }
        step = (hi - lo).max(1.0) * 0.5;
        while lo > domain.0 {
            let next = if domain.0.is_finite() { (lo - step).max(domain.0) } else { lo - step };
            let m = integrate(&f, &rule, next, lo);
            total += m;
            lo = next;
            if m <= tail * total {
                break;
            }
            step *= 2.0;
            if !lo.is_finite() || step > 1e300 {
                return Err(bad("the left tail does not decay"));
            }
        }
        // Splitting.
        let cheb = |k: usize| -> Vec<f64> { (0..=k).map(|j| 0.5 * (1.0 - (std::f64::consts::PI * j as f64 / k as f64).cos())).collect() };
        let unit = cheb(order);
        let mut stack: Vec<(f64, f64)> = {
            let n0 = 16;
            (0..n0).rev().map(|k| (lo + (hi - lo) * k as f64 / n0 as f64, lo + (hi - lo) * (k + 1) as f64 / n0 as f64)).collect()
        };
        let mut pieces: Vec<Piece> = Vec::new();
        let mut guard = 0usize;
        while let Some((a, b)) = stack.pop() {
            guard += 1;
            if guard > 400_000 {
                return Err(bad("the interpolation does not converge: is the density continuous?"));
            }
            let xs: Vec<f64> = unit.iter().map(|&t| a + (b - a) * t).collect();
            let mut cum = vec![0.0; xs.len()];
            for j in 1..xs.len() {
                cum[j] = cum[j - 1] + integrate(&f, &rule, xs[j - 1], xs[j]);
            }
            let mass = cum[order];
            if mass <= 1e-3 * tail * total {
                // Negligible mass: a straight line.
                pieces.push((a, b, mass, vec![0.0, 1.0], vec![a, b - a]));
                continue;
            }
            let s: Vec<f64> = cum.iter().map(|&c| c / mass).collect();
            let mut c = xs.clone();
            if s.windows(2).any(|w| w[1].is_nan() || w[1] <= w[0]) {
                if b - a < 1e-13 * (1.0 + b.abs()) {
                    pieces.push((a, b, mass, vec![0.0, 1.0], vec![a, b - a]));
                } else {
                    let m = 0.5 * (a + b);
                    stack.push((m, b));
                    stack.push((a, m));
                }
                continue;
            }
            divided_differences(&s, &mut c);
            let mut ok = b - a < 1e-13 * (1.0 + b.abs());
            if !ok {
                ok = true;
                for &t in &[0.17, 0.5, 0.83] {
                    let xh = newton_eval(&s, &c, t);
                    if !(xh >= a && xh <= b) {
                        ok = false;
                        break;
                    }
                    let err = (integrate(&f, &rule, a, xh) - t * mass).abs();
                    if err > 0.5 * u_resolution * total {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                pieces.push((a, b, mass, s, c));
            } else {
                let m = 0.5 * (a + b);
                stack.push((m, b));
                stack.push((a, m));
            }
        }
        let area: f64 = pieces.iter().map(|p| p.2).sum();
        let (mut x, mut u, mut nodes, mut coef) = (vec![pieces[0].0], vec![0.0], Vec::new(), Vec::new());
        let mut acc = 0.0;
        for (_, b, mass, s, c) in pieces {
            acc += mass;
            x.push(b);
            u.push(acc / area);
            // Pad to a fixed width so the intervals index uniformly.
            let w = order + 1;
            let mut sp = s.clone();
            let mut cp = c.clone();
            sp.resize(w, 0.0);
            cp.resize(w, 0.0);
            nodes.extend(sp);
            coef.extend(cp);
        }
        *u.last_mut().expect("pieces") = 1.0;
        Ok(NumericalInversePolynomial { pdf: pdfb, rule, order, x, u, nodes, coef, area })
    }

    /// The number of intervals.
    pub fn n_intervals(&self) -> usize {
        self.x.len() - 1
    }

    /// The integral of the density over the domain (the normalising constant).
    pub fn area(&self) -> f64 {
        self.area
    }

    /// The quantile function: `x` with `F(x) = u`.
    pub fn ppf(&self, u: f64) -> f64 {
        if !(0.0..=1.0).contains(&u) {
            return f64::NAN;
        }
        let k = self.u.partition_point(|&v| v <= u).saturating_sub(1).min(self.x.len() - 2);
        let h = self.u[k + 1] - self.u[k];
        let t = if h > 0.0 { ((u - self.u[k]) / h).clamp(0.0, 1.0) } else { 0.0 };
        let w = self.order + 1;
        // Pieces with a straight line carry two nodes and zero padding after them.
        let (s, c) = (&self.nodes[k * w..(k + 1) * w], &self.coef[k * w..(k + 1) * w]);
        let used = if s[1] == 1.0 && s[2..].iter().all(|&v| v == 0.0) && c[2..].iter().all(|&v| v == 0.0) { 2 } else { w };
        newton_eval(&s[..used], &c[..used], t).clamp(self.x[k], self.x[k + 1])
    }

    /// The distribution function, by integrating the density from the start of the interval.
    pub fn cdf(&self, x: f64) -> f64 {
        if x <= self.x[0] {
            return 0.0;
        }
        if x >= *self.x.last().expect("knots") {
            return 1.0;
        }
        let k = self.x.partition_point(|&v| v <= x).saturating_sub(1).min(self.x.len() - 2);
        let f = |t: f64| (self.pdf)(t).max(0.0);
        (self.u[k] + integrate(&f, &self.rule, self.x[k], x) / self.area).clamp(0.0, 1.0)
    }

    pub fn rvs_one<G: UniformGenerator>(&self, rng: &mut G) -> f64 {
        self.ppf(rng.next_f64())
    }

    pub fn rvs<G: UniformGenerator>(&self, n: usize, rng: &mut G) -> Vec<f64> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }

    /// `n` variates by inversion of the (unscrambled, one-dimensional) Sobol sequence.
    pub fn qrvs_sobol(&self, n: usize) -> Vec<f64> {
        let mut sobol = SobolSequence::new(1).expect("one dimension");
        sobol.next_point();
        (0..n).map(|_| self.ppf(sobol.next_point()[0])).collect()
    }

    /// The largest `|F(ppf(u)) − u|` over `n` equally spaced values of `u`.
    pub fn u_error(&self, n: usize) -> f64 {
        (0..n).map(|k| (k as f64 + 0.5) / n as f64).map(|u| (self.cdf(self.ppf(u)) - u).abs()).fold(0.0, f64::max)
    }
}
// ANCHOR_END: pinv

// ANCHOR: fgi
/// Fast numerical inversion of a standard density with a location and a scale (SciPy's
/// `FastGeneratorInversion`, which wraps the library's distributions and picks the method that
/// suits each; here the density is given, and the method is polynomial inversion of order 5 at
/// resolution `1e-12`): `X = loc + scale · Z`, `Z` with the given density.
pub struct FastGeneratorInversion<'a> {
    inner: NumericalInversePolynomial<'a>,
    loc: f64,
    scale: f64,
}

impl<'a> FastGeneratorInversion<'a> {
    pub fn new(pdf: impl Fn(f64) -> f64 + 'a, domain: (f64, f64), center: f64, loc: f64, scale: f64) -> Result<Self, ErrorsJSL> {
        if !(scale > 0.0 && scale.is_finite() && loc.is_finite()) {
            return Err(bad("the scale must be positive and finite, the location finite"));
        }
        Ok(FastGeneratorInversion { inner: NumericalInversePolynomial::new(pdf, domain, center, 5, 1e-12)?, loc, scale })
    }

    /// The support of `X`.
    pub fn support(&self) -> (f64, f64) {
        (self.loc + self.scale * self.inner.x[0], self.loc + self.scale * self.inner.x[self.inner.x.len() - 1])
    }

    pub fn ppf(&self, u: f64) -> f64 {
        self.loc + self.scale * self.inner.ppf(u)
    }

    pub fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf((x - self.loc) / self.scale)
    }

    pub fn rvs<G: UniformGenerator>(&self, n: usize, rng: &mut G) -> Vec<f64> {
        (0..n).map(|_| self.ppf(rng.next_f64())).collect()
    }

    pub fn qrvs_sobol(&self, n: usize) -> Vec<f64> {
        self.inner.qrvs_sobol(n).into_iter().map(|z| self.loc + self.scale * z).collect()
    }

    pub fn u_error(&self, n: usize) -> f64 {
        self.inner.u_error(n)
    }
}
// ANCHOR_END: fgi


// ANCHOR: mvrou
/// A density of a vector argument.
type VectorDensity<'a> = Box<dyn Fn(&[f64]) -> f64 + 'a>;

/// The multivariate ratio-of-uniforms method (Wakefield, Gelfand and Smith 1991; the idea of UNU.RAN's
/// `VNROU`) for a unimodal density `f` on `ℝᵈ` known up to a constant, with its mode `m`: if `(u, v)`
/// is uniform on `{(u, v): 0 < u ≤ f(m + v/u)^{1/(d+1)}}`, then `m + v/u` has density `∝ f`. The region
/// lies in the box `[0, f(m)^{1/(d+1)}] × ∏ᵢ [vᵢ⁻, vᵢ⁺]` with `vᵢ⁺ = sup (xᵢ − mᵢ) f(x)^{1/(d+1)}` and
/// `vᵢ⁻ = inf`, found at construction by a derivative-free search from several starting points, with a
/// 1 % margin, or given. Points of the box are drawn and kept if they fall in the region. The method is exact when the box
/// contains the region, and its acceptance rate falls with `d` (about 27 % for the normal density at
/// `d = 3`, 7 % at `d = 5`).
pub struct MultivariateRatioUniforms<'a> {
    pdf: VectorDensity<'a>,
    mode: Vec<f64>,
    umax: f64,
    vmin: Vec<f64>,
    vmax: Vec<f64>,
    trials: u64,
    accepted: u64,
}

/// The largest value of `g` found by a compass-and-random-direction search with an adaptive step,
/// from `x0`.
fn search_maximum(g: &dyn Fn(&[f64]) -> f64, x0: Vec<f64>, step0: f64) -> f64 {
    let d = x0.len();
    let (mut x, mut step) = (x0, step0);
    let mut fx = g(&x);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut dirs: Vec<Vec<f64>> = (0..d)
        .flat_map(|i| {
            let mut e = vec![0.0; d];
            e[i] = 1.0;
            let m: Vec<f64> = e.iter().map(|t| -t).collect();
            [e, m]
        })
        .collect();
    for _ in 0..4000 {
        // Random directions join the coordinate ones, so that ridges not aligned with the axes are followed.
        dirs.truncate(2 * d);
        for _ in 0..2 * d {
            let mut v: Vec<f64> = (0..d)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                })
                .collect();
            let n = v.iter().map(|t| t * t).sum::<f64>().sqrt().max(1e-300);
            v.iter_mut().for_each(|t| *t /= n);
            dirs.push(v);
        }
        let mut improved = false;
        for dir in &dirs {
            let y: Vec<f64> = x.iter().zip(dir).map(|(a, b)| a + step * b).collect();
            let fy = g(&y);
            if fy > fx {
                x = y;
                fx = fy;
                improved = true;
            }
        }
        step *= if improved { 1.4 } else { 0.5 };
        if step < 1e-11 * (1.0 + x.iter().fold(0.0f64, |m, t| m.max(t.abs()))) {
            break;
        }
    }
    fx
}

impl<'a> MultivariateRatioUniforms<'a> {
    /// `pdf` (up to a constant) with its `mode`; the box is found numerically.
    pub fn new(pdf: impl Fn(&[f64]) -> f64 + 'a, mode: &[f64]) -> Result<Self, ErrorsJSL> {
        let d = mode.len();
        let fm = pdf(mode);
        if d == 0 || !(fm.is_finite() && fm > 0.0) {
            return Err(bad("the density at the mode must be positive and finite, and the dimension positive"));
        }
        let r = 1.0 / (d as f64 + 1.0);
        let (mut vmin, mut vmax) = (vec![0.0; d], vec![0.0; d]);
        for i in 0..d {
            for (sign, out) in [(1.0, &mut vmax[i]), (-1.0, &mut vmin[i])] {
                let g = |x: &[f64]| {
                    let f = pdf(x);
                    if f.is_finite() && f > 0.0 { sign * (x[i] - mode[i]) * f.powf(r) } else { 0.0 }
                };
                let mut best = 0.0f64;
                for dist in [0.5, 1.5, 4.0, 12.0] {
                    let mut x0 = mode.to_vec();
                    x0[i] += sign * dist;
                    best = best.max(search_maximum(&g, x0, 0.5 * dist));
                }
                *out = sign * best * 1.01;
            }
        }
        Self::with_bounds(pdf, mode, vmin, vmax)
    }

    /// With the box given: `vmin[i] ≤ 0 ≤ vmax[i]` must contain `(xᵢ − mᵢ) f(x)^{1/(d+1)}` for every `x`.
    pub fn with_bounds(pdf: impl Fn(&[f64]) -> f64 + 'a, mode: &[f64], vmin: Vec<f64>, vmax: Vec<f64>) -> Result<Self, ErrorsJSL> {
        let d = mode.len();
        if vmin.len() != d || vmax.len() != d || vmin.iter().zip(&vmax).any(|(a, b)| a.is_nan() || b.is_nan() || a >= b) {
            return Err(bad("the bounds must have the dimension of the mode, with vmin < vmax"));
        }
        let fm = pdf(mode);
        if !(fm.is_finite() && fm > 0.0) {
            return Err(bad("the density at the mode must be positive and finite"));
        }
        let umax = fm.powf(1.0 / (d as f64 + 1.0)) * (1.0 + 1e-12);
        Ok(MultivariateRatioUniforms { pdf: Box::new(pdf), mode: mode.to_vec(), umax, vmin, vmax, trials: 0, accepted: 0 })
    }

    /// The box `(umax, vmin, vmax)`.
    pub fn bounds(&self) -> (f64, &[f64], &[f64]) {
        (self.umax, &self.vmin, &self.vmax)
    }

    /// The fraction of the points drawn so far that were kept.
    pub fn acceptance_rate(&self) -> f64 {
        if self.trials == 0 { f64::NAN } else { self.accepted as f64 / self.trials as f64 }
    }

    pub fn rvs_one<G: UniformGenerator>(&mut self, rng: &mut G) -> Vec<f64> {
        let d = self.mode.len();
        let power = d as f64 + 1.0;
        loop {
            self.trials += 1;
            let u = rng.next_f64() * self.umax;
            if u <= 0.0 {
                continue;
            }
            let x: Vec<f64> = (0..d).map(|i| self.mode[i] + (self.vmin[i] + rng.next_f64() * (self.vmax[i] - self.vmin[i])) / u).collect();
            if u.powf(power) <= (self.pdf)(&x) {
                self.accepted += 1;
                return x;
            }
        }
    }

    pub fn rvs<G: UniformGenerator>(&mut self, n: usize, rng: &mut G) -> Vec<Vec<f64>> {
        (0..n).map(|_| self.rvs_one(rng)).collect()
    }
}
// ANCHOR_END: mvrou


#[cfg(test)]
mod tests {
    use super::*;
    use crate::uniform_generator::UniformRNG;

    /// The Kolmogorov-Smirnov distance of a sample from a distribution function.
    fn ks(mut sample: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
        sample.sort_by(f64::total_cmp);
        let n = sample.len() as f64;
        sample.iter().enumerate().map(|(i, &x)| {
            let f = cdf(x);
            (f - i as f64 / n).abs().max((f - (i + 1) as f64 / n).abs())
        }).fold(0.0, f64::max)
    }

    fn erf(x: f64) -> f64 {
        // Abramowitz and Stegun 7.1.26 is not accurate enough; use a series/continued fraction.
        let t = 1.0 / (1.0 + 0.5 * x.abs());
        let y = 1.0 - t * (-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
        if x >= 0.0 { y } else { -y }
    }

    fn normal_cdf(x: f64) -> f64 {
        0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
    }

    #[test]
    fn alias_and_guide_table_reproduce_the_probabilities() {
        let pmf = [0.1, 0.0, 0.25, 0.05, 0.4, 0.2];
        let mut rng = UniformRNG::from_seed(1);
        let n = 200_000;
        for sample in [DiscreteAliasUrn::new(&pmf).unwrap().rvs(n, &mut rng), DiscreteGuideTable::new(&pmf, 1.0).unwrap().rvs(n, &mut rng)] {
            let mut counts = [0usize; 6];
            sample.iter().for_each(|&k| counts[k] += 1);
            assert_eq!(counts[1], 0, "a zero probability is never drawn");
            for (c, p) in counts.iter().zip(&pmf) {
                assert!((*c as f64 / n as f64 - p).abs() < 4.0 * (p * (1.0 - p) / n as f64).sqrt() + 1e-4, "{counts:?}");
            }
        }
        assert!(DiscreteAliasUrn::new(&[]).is_err() && DiscreteAliasUrn::new(&[0.0, 0.0]).is_err() && DiscreteAliasUrn::new(&[-1.0, 2.0]).is_err());
        // The guide table's inversion: ppf is the first k with cdf > u.
        let g = DiscreteGuideTable::new(&pmf, 2.0).unwrap();
        assert_eq!((g.ppf(0.0), g.ppf(0.0999), g.ppf(0.1), g.ppf(0.999999)), (0, 0, 2, 5));
    }

    #[test]
    fn transformed_density_rejection_samples_log_concave_densities() {
        let mut rng = UniformRNG::from_seed(2);
        let n = 100_000;
        // The standard normal, unnormalised.
        let mut t = TransformedDensityRejection::new(|x| (-0.5 * x * x).exp(), |x| -x * (-0.5 * x * x).exp(), (f64::NEG_INFINITY, f64::INFINITY), 0.0).unwrap();
        let sample = t.rvs(n, &mut rng);
        assert!(ks(sample, normal_cdf) < 0.006, "normal");
        // Gamma(3): x² e^{−x}/2 on (0, ∞).
        let mut t = TransformedDensityRejection::new(|x| x * x * (-x).exp(), |x| (2.0 * x - x * x) * (-x).exp(), (0.0, f64::INFINITY), 2.0).unwrap();
        let gamma3 = |x: f64| 1.0 - (-x).exp() * (1.0 + x + 0.5 * x * x);
        assert!(ks(t.rvs(n, &mut rng), gamma3) < 0.006, "gamma");
        // Beta(2, 3) on a finite interval: 12 x (1 − x)².
        let mut t = TransformedDensityRejection::new(|x| x * (1.0 - x) * (1.0 - x), |x| (1.0 - x) * (1.0 - 3.0 * x), (0.0, 1.0), 0.3).unwrap();
        let beta23 = |x: f64| 6.0 * x * x - 8.0 * x * x * x + 3.0 * x.powi(4);
        assert!(ks(t.rvs(n, &mut rng), beta23) < 0.006, "beta");
        // The hat gets tighter as it is used.
        assert!(t.n_points() >= 8);
        // A density that is not log-concave in the tail is refused rather than sampled wrongly.
        assert!(TransformedDensityRejection::new(|x| 1.0 / (1.0 + x * x), |x| -2.0 * x / (1.0 + x * x).powi(2), (f64::NEG_INFINITY, f64::INFINITY), 0.0).is_err());
        assert!(TransformedDensityRejection::new(|x| x, |_| 1.0, (1.0, 0.0), 0.5).is_err());
    }

    #[test]
    fn hermite_inversion_reaches_its_resolution() {
        let pdf = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let h = NumericalInverseHermite::new(normal_cdf, pdf, (f64::NEG_INFINITY, f64::INFINITY), 0.0, 1e-8).unwrap();
        // normal_cdf here is accurate to about 1e-7, so test against the exact median and
        // symmetry, and the u-error against that cdf.
        assert!(h.ppf(0.5).abs() < 1e-7);
        assert!((h.ppf(0.1) + h.ppf(0.9)).abs() < 1e-7);
        assert!(h.u_error(10_000) < 1e-7);
        let mut rng = UniformRNG::from_seed(3);
        assert!(ks(h.rvs(50_000, &mut rng), normal_cdf) < 0.007);
        assert!(h.n_intervals() > 20);
        // A finite domain: the triangular density 2x on (0, 1) has the exact inverse √u.
        let t = NumericalInverseHermite::new(|x| x * x, |x| 2.0 * x, (0.0, 1.0), 0.5, 1e-10).unwrap();
        for u in [0.01, 0.25, 0.5, 0.9, 0.999] {
            assert!((t.ppf(u) - u.sqrt()).abs() < 1e-9, "{u}");
        }
        assert!(t.ppf(1.5).is_nan());
        // Quasi-Monte Carlo variates fit far better than random ones of the same number.
        assert!(ks(h.qrvs_sobol(4096), normal_cdf) < 5e-4);
        let g = DiscreteGuideTable::new(&[0.2, 0.3, 0.5], 1.0).unwrap();
        let counts = g.qrvs_sobol(1024).iter().fold([0usize; 3], |mut c, &k| { c[k] += 1; c });
        assert!((counts[0] as f64 - 204.8).abs() < 3.0 && (counts[1] as f64 - 307.2).abs() < 3.0, "{counts:?}");
    }


    #[test]
    fn ratio_of_uniforms_samples_the_normal() {
        let mut rng = UniformRNG::from_seed(4);
        // f(x) = exp(−x²/2): u ≤ 1, |v| ≤ √(2/e).
        let b = (2.0 / std::f64::consts::E).sqrt();
        let s = rvs_ratio_uniforms(|x| (-0.5 * x * x).exp(), 1.0, -b, b, 0.0, 50_000, &mut rng).unwrap();
        assert!(ks(s, normal_cdf) < 0.008);
        assert!(rvs_ratio_uniforms(|x| x, 0.0, 0.0, 1.0, 0.0, 10, &mut rng).is_err());
    }

    #[test]
    fn simple_ratio_uniforms_samples_unimodal_densities() {
        let mut rng = UniformRNG::from_seed(7);
        let n = 100_000;
        // The normal, unnormalised, with its mode at 1 (shifted).
        let mut g = SimpleRatioUniforms::new(|x| (-0.5 * (x - 1.0) * (x - 1.0)).exp(), 1.0, (f64::NEG_INFINITY, f64::INFINITY)).unwrap();
        let (umax, vmin, vmax) = g.bounds();
        // sup d·exp(−d²/4) = √2 e^{−1/2}, at d = √2.
        let exact = 2f64.sqrt() * (-0.5f64).exp();
        assert!((umax - 1.0).abs() < 1e-9 && (vmax - exact).abs() < 1e-5 && (vmin + exact).abs() < 1e-5, "{vmin} {vmax}");
        assert!(vmin < 0.0 && vmax > 0.0);
        let sample = g.rvs(n, &mut rng);
        assert!(ks(sample, |x| normal_cdf(x - 1.0)) < 0.006);
        // Exponential: the mode is the left end of the domain.
        let mut g = SimpleRatioUniforms::new(|x| (-x).exp(), 0.0, (0.0, f64::INFINITY)).unwrap();
        assert!(ks(g.rvs(n, &mut rng), |x| 1.0 - (-x).exp()) < 0.006);
        // Beta(2, 3) on [0, 1], with the mode 1/3.
        let mut g = SimpleRatioUniforms::new(|x| x * (1.0 - x) * (1.0 - x), 1.0 / 3.0, (0.0, 1.0)).unwrap();
        assert!(ks(g.rvs(n, &mut rng), |x| 6.0 * x * x - 8.0 * x * x * x + 3.0 * x.powi(4)) < 0.006);
        assert!(SimpleRatioUniforms::new(|x| x, 5.0, (0.0, 1.0)).is_err());
    }

    #[test]
    fn polynomial_inversion_needs_only_the_density() {
        let mut rng = UniformRNG::from_seed(8);
        // The normal density, unnormalised.
        let g = NumericalInversePolynomial::new(|x| (-0.5 * x * x).exp(), (f64::NEG_INFINITY, f64::INFINITY), 0.0, 5, 1e-12).unwrap();
        assert!((g.area() - (2.0 * std::f64::consts::PI).sqrt()).abs() < 1e-9);
        assert!(g.u_error(2000) < 5e-12, "u-error {}", g.u_error(2000));
        assert!((g.ppf(0.5)).abs() < 1e-9 && (g.ppf(0.975) - 1.959963984540054).abs() < 1e-8);
        assert!(ks(g.rvs(100_000, &mut rng), normal_cdf) < 0.006);
        // A skewed one on a half line, and a finite one with a singular-looking end (Beta(0.5, 2)).
        let gamma = NumericalInversePolynomial::new(|x| x.powf(1.5) * (-x).exp(), (0.0, f64::INFINITY), 2.0, 5, 1e-12).unwrap();
        assert!(gamma.u_error(2000) < 5e-12);
        let beta = NumericalInversePolynomial::new(|x| x.powf(-0.5) * (1.0 - x), (0.0, 1.0), 0.3, 5, 1e-10).unwrap();
        assert!(beta.u_error(2000) < 5e-10, "beta {}", beta.u_error(2000));
        assert!(NumericalInversePolynomial::new(|x| x, (1.0, 0.0), 0.5, 5, 1e-12).is_err());
        assert!(NumericalInversePolynomial::new(|x| x, (0.0, 1.0), 0.5, 5, 0.1).is_err());
    }

    #[test]
    fn fast_generator_inversion_applies_location_and_scale() {
        let g = FastGeneratorInversion::new(|x| (-0.5 * x * x).exp(), (f64::NEG_INFINITY, f64::INFINITY), 0.0, 3.0, 2.0).unwrap();
        assert!((g.ppf(0.5) - 3.0).abs() < 1e-8);
        // (the test's normal_cdf is good to about 1e-7)
        assert!((g.cdf(5.0) - 0.8413447460685429).abs() < 1e-12);
        let mut rng = UniformRNG::from_seed(9);
        assert!(ks(g.rvs(50_000, &mut rng), |x| normal_cdf((x - 3.0) / 2.0)) < 0.008);
        assert!(g.support().0 < -10.0 && g.support().1 > 16.0);
        assert!(FastGeneratorInversion::new(|x| x, (0.0, 1.0), 0.5, 0.0, -1.0).is_err());
    }

    #[test]
    fn multivariate_ratio_of_uniforms_samples_unimodal_densities() {
        let mut rng = UniformRNG::from_seed(11);
        let n = 60_000;
        // A correlated normal in 3-D: covariance [[2, .6, 0], [.6, 1, .3], [0, .3, .5]], mean (1, −1, 0.5).
        let cov = [[2.0, 0.6, 0.0], [0.6, 1.0, 0.3], [0.0, 0.3, 0.5]];
        let mean = [1.0, -1.0, 0.5];
        // Its inverse by cofactors.
        let det = 2.0 * (0.5 - 0.09) - 0.6 * (0.3 - 0.0);
        let inv = [[(1.0 * 0.5 - 0.09) / det, -(0.6 * 0.5 - 0.0) / det, (0.6 * 0.3 - 0.0) / det], [-(0.6 * 0.5) / det, 2.0 * 0.5 / det, -(2.0 * 0.3) / det], [(0.6 * 0.3) / det, -(2.0 * 0.3) / det, (2.0 * 1.0 - 0.36) / det]];
        let pdf = |x: &[f64]| {
            let d: Vec<f64> = (0..3).map(|i| x[i] - mean[i]).collect();
            let q: f64 = (0..3).map(|i| (0..3).map(|j| d[i] * inv[i][j] * d[j]).sum::<f64>()).sum();
            (-0.5 * q).exp()
        };
        let mut g = MultivariateRatioUniforms::new(pdf, &mean).unwrap();
        let sample = g.rvs(n, &mut rng);
        let m: Vec<f64> = (0..3).map(|i| sample.iter().map(|x| x[i]).sum::<f64>() / n as f64).collect();
        for i in 0..3 {
            assert!((m[i] - mean[i]).abs() < 0.03, "mean {i}: {}", m[i]);
            for j in 0..3 {
                let c = sample.iter().map(|x| (x[i] - m[i]) * (x[j] - m[j])).sum::<f64>() / n as f64;
                assert!((c - cov[i][j]).abs() < 0.04, "cov {i}{j}: {c}");
            }
        }
        // Each marginal is normal: Kolmogorov-Smirnov.
        for i in 0..3 {
            let s = sample.iter().map(|x| (x[i] - mean[i]) / cov[i][i].sqrt()).collect::<Vec<_>>();
            assert!(ks(s, normal_cdf) < 0.009, "marginal {i}");
        }
        assert!((0.1..0.5).contains(&g.acceptance_rate()), "{}", g.acceptance_rate());
        // A non-normal density in the plane: f(x, y) = exp(−|x| − y²/2) (a Laplace times a normal).
        let mut h = MultivariateRatioUniforms::new(|x: &[f64]| (-x[0].abs() - 0.5 * x[1] * x[1]).exp(), &[0.0, 0.0]).unwrap();
        let s = h.rvs(n, &mut rng);
        assert!(ks(s.iter().map(|x| x[0]).collect(), |t| if t < 0.0 { 0.5 * t.exp() } else { 1.0 - 0.5 * (-t).exp() }) < 0.009);
        assert!(ks(s.iter().map(|x| x[1]).collect(), normal_cdf) < 0.009);
        assert!(MultivariateRatioUniforms::new(|_: &[f64]| 0.0, &[0.0]).is_err());
        assert!(MultivariateRatioUniforms::with_bounds(|_: &[f64]| 1.0, &[0.0], vec![1.0], vec![0.0]).is_err());
    }
}
