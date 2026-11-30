# Random variate generation from a given density: alias, rejection, inversion

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Generate random numbers from a distribution given only by its density (or probability mass function, or distribution function), quickly and with a known error, without a hand-made generator for each distribution |
| **Devised by** | Alastair Walker (1974, 1977), the alias method, in Michael Vose's form (1991); Gilks and Wild (1992), adaptive rejection sampling; Wolfgang Hörmann (1995), transformed density rejection; Albert Kinderman and John Monahan (1977), the ratio of uniforms; Wolfgang Hörmann and Josef Leydold (2003), numerical inversion by Hermite interpolation; Gerhard Derflinger, Hörmann and Leydold (2010), polynomial inversion from the density alone; Leydold (2001), the simple ratio of uniforms; the UNU.RAN library of Leydold and Hörmann, which `scipy.stats.sampling` wraps |
| **Accuracy** | Rejection and alias sampling are exact (up to the uniform generator). Inversion is exact to a chosen u-resolution, $10^{-12}$ by default |
| **Cost** | Alias: set-up $O(n)$, then one uniform per variate. Rejection: a few evaluations of the density per variate. Inversion: set-up of a few thousand density and distribution evaluations, then a search and a cubic per variate |
| **Read first** | [Sampling from probability distributions](distributions.md) |
| **API** | [`DiscreteAliasUrn`](../../api/lib_jsl_random/sampling/struct.DiscreteAliasUrn.html), [`DiscreteGuideTable`](../../api/lib_jsl_random/sampling/struct.DiscreteGuideTable.html), [`TransformedDensityRejection`](../../api/lib_jsl_random/sampling/struct.TransformedDensityRejection.html), [`NumericalInverseHermite`](../../api/lib_jsl_random/sampling/struct.NumericalInverseHermite.html), [`rvs_ratio_uniforms`](../../api/lib_jsl_random/sampling/fn.rvs_ratio_uniforms.html), [`SimpleRatioUniforms`](../../api/lib_jsl_random/sampling/struct.SimpleRatioUniforms.html), [`NumericalInversePolynomial`](../../api/lib_jsl_random/sampling/struct.NumericalInversePolynomial.html), [`FastGeneratorInversion`](../../api/lib_jsl_random/sampling/struct.FastGeneratorInversion.html) |

</div>

## Overview

The distributions that have their own generator, normal, gamma, binomial and so on, are few. In practice one often has a density, perhaps unnormalised, from a model or a fit, and needs samples from it. The methods of this entry do that for any density that has a certain shape, or for any distribution function:

- the **alias method** and **guide-table inversion** sample a *discrete* distribution given by its probabilities;
- **transformed density rejection** samples any *log-concave* density, using its tangents to build a bounding curve;
- the **ratio of uniforms** needs only the density and a rectangle that contains a certain region;
- **numerical inversion** by Hermite interpolation samples any distribution whose distribution function and density can be evaluated, by tabulating the quantile function.

Each generator draws from any [`UniformGenerator`](../../api/lib_jsl_random/uniform_generator/trait.UniformGenerator.html), and the densities are closures. The results are exact or accurate to a stated resolution, but they are not SciPy's numbers for the same seed, since the uniform streams differ.

## Where it is used

Sometimes only the density of a distribution is known.

- **Custom distributions.** Sampling from a fitted or measured density in simulation of materials, noise and particle physics.
- **Fast sampling from discrete distributions.** The alias method draws from a table of probabilities in constant time, used in language models and simulation.
- **Rejection and inversion.** The two basic ideas that all of the more elaborate generators build on.

## History

Walker published the alias method in 1974 and 1977 as a way to sample a discrete distribution in constant time, and Michael Vose (1991) gave the simple linear-time construction used here. The guide table is older: Chen and Asau (1974) added it to sequential inversion to shorten the search. Rejection from a hat made of tangents is due to Gilks and Wild (1992), who made it *adaptive*: each rejected point refines the hat. Hörmann (1995) generalised the construction from the logarithm to other transformations and called it transformed density rejection. Kinderman and Monahan (1977) found that a uniform point in a certain planar region, divided coordinate by coordinate, has the wanted density. Hörmann and Leydold (2003) made numerical inversion practical with the Hermite interpolation of the quantile function that this entry describes. The UNU.RAN library collected these methods behind one interface, and SciPy 1.8 wrapped them in `scipy.stats.sampling`.

## The idea

### The alias method

Take $n$ equally likely *columns*. Give each column one outcome with probability $p_k$ and an *alias*, another outcome, for the rest. A variate is then: pick a column uniformly, then keep its own outcome with probability $p_k$ and otherwise return the alias. The columns are built by pairing: an outcome with probability below $1/n$ is given a column of its own, and the column is topped up with an outcome of probability above $1/n$, whose remaining probability then falls by the amount used. Repeating this fills all $n$ columns in $O(n)$ steps. One uniform number $x \in [0, n)$ does both choices: its integer part picks the column and its fractional part is compared with $p_k$.

### Guide-table inversion

Sequential inversion returns the first $k$ with $F(k) > u$, which takes $O(n)$ comparisons. A **guide table** stores, for each of $m$ equal slices of $[0, 1)$, the first $k$ whose cumulative probability reaches the slice's lower end. The search for a given $u$ starts there, and with $m \ge n$ slices it takes a constant number of steps on average.

### Transformed density rejection

If $\log f$ is concave, its tangent lines lie above it. At construction points $x_1 < \dots < x_k$ with slopes $s_i = (\log f)'(x_i)$ the minimum of the tangents is a concave piecewise-linear bound, so
$$f(x) \le h(x) = \min_i \exp\bigl(\log f(x_i) + s_i(x - x_i)\bigr).$$
The **hat** $h$ is made of exponential pieces, each easy to integrate and to invert. To sample: choose a piece with probability proportional to its area, invert the exponential distribution function within it to get $x$, and accept $x$ if $u\,h(x) \le f(x)$ with $u$ uniform on $(0, 1)$. The accepted points have density proportional to $f$ exactly. When $x$ is rejected it becomes a new construction point, which cuts the hat down where it was loosest; this keeps the sampler exact while its acceptance rate rises (Gilks and Wild's adaptive rejection sampling).

The tails need care: for an infinite interval the outermost tangents must slope towards zero, positive at the left end and negative at the right, or the hat has infinite area. The construction starts at a point near the mode and steps outward until the slopes have the right signs, and then adds points further out, where a density that is not log-concave usually gives itself away: the slopes of $\log f$ at the construction points must not increase from left to right.

### The ratio of uniforms

If $(U, V)$ is uniform on $\{(u, v): 0 < u \le \sqrt{f(v/u)}\}$ then $V/U$ has density proportional to $f$. The region is bounded when $f$ and $x^2 f(x)$ are bounded, and contained in $[0, \sup\sqrt f] \times [\inf x\sqrt{f(x)}, \sup x\sqrt{f(x)}]$. Points are drawn from that rectangle and kept if they fall in the region. A shift $c$ of the centre, $v/u + c$, can enlarge the region's acceptance rate.

### Numerical inversion by Hermite interpolation

The quantile function $x(u) = F^{-1}(u)$ has derivative $dx/du = 1/f(x)$. At the ends of an interval in $x$, $[x_i, x_{i+1}]$, the values $x_i$, $x_{i+1}$, $F_i$, $F_{i+1}$ and the derivatives $1/f(x_i)$, $1/f(x_{i+1})$ determine a cubic in $u$ that interpolates $x(u)$ on $[F_i, F_{i+1}]$ (the cubic Hermite polynomial). The interval is accepted when the cubic inverts $F$ well in the middle: $|F(\hat x(u_m)) - u_m| \le \varepsilon/2$ with $u_m = (F_i + F_{i+1})/2$, and otherwise halved in $x$. For smooth densities the interpolation error falls like the fourth power of the interval, so a few thousand intervals reach $10^{-12}$. A quantile or a variate then costs a binary search of the table of $F_i$ and one cubic. Infinite tails are cut where $F$ or $1 - F$ falls below $\varepsilon/10$. The **u-error** $\max|F(\hat x(u)) - u|$ measures the result.

## Algorithm

**Alias set-up** for probabilities $p_1, \dots, p_n$ (normalised to sum to 1) and scaled values $q_k = np_k$:

1. Put the indices with $q_k < 1$ in a list `small` and the others in `large`.
2. While both lists are non-empty: take $s$ from `small` and $l$ from `large`. Set the column of $s$: probability $q_s$, alias $l$. Set $q_l \leftarrow q_l - (1 - q_s)$, and move $l$ to `small` if it is now below 1.
3. The columns left over get probability 1.

**Transformed density rejection**, one variate:

1. Draw $u$ uniform in $(0, \text{area of the hat})$ and find the piece that holds it by binary search of the cumulative areas.
2. Invert the exponential distribution function of the piece at the remaining area to get $x$.
3. If $u'\,h(x) \le f(x)$ for a fresh uniform $u'$, return $x$.
4. Otherwise add $x$ to the construction points (if there are fewer than 100 and $\log f$ stays concave there), rebuild the hat, and go to 1.

**Hermite inversion**, set-up: divide $(a, b)$ into 20 equal parts, and check each part as above, halving in $x$ the parts that fail, until none does.

### The simple ratio of uniforms

Ratio of uniforms needs a bounding rectangle, which for a unimodal density with its mode at $m$ is $[0, \sqrt{f(m)}] \times [v_-, v_+]$ with $v_+ = \sup_{x > m}(x - m)\sqrt{f(x)}$ and $v_- = \inf_{x < m}(x - m)\sqrt{f(x)}$ (Leydold's SROU). The library finds the two suprema numerically, by a scan over geometrically spaced points and a golden-section search, so the density needs neither normalising nor a derivative.

### Reproducing NumPy's streams

`lib_jsl_random::numpy::Pcg64::from_seed(seed)` is NumPy's `default_rng(seed)`: the `SeedSequence` mixing of the seed into four 64-bit words, then the PCG64 generator (a 128-bit linear congruential generator with the XSL-RR output function), with `next_f64` equal to `Generator.random()`. It is checked against NumPy's `random()` and `random_raw()` for seeds of one to three words. Any function here that takes a generator then draws the numbers SciPy draws for `random_state=seed`, so the library's output can be compared with SciPy's value for value where the algorithms agree.

### The multivariate ratio of uniforms

In $d$ dimensions the region is $\{(u, \mathbf v) : 0 < u \le f(\mathbf m + \mathbf v/u)^{1/(d+1)}\}$ for a unimodal density $f$ with mode $\mathbf m$, and $\mathbf m + \mathbf v/u$ has density proportional to $f$ when $(u, \mathbf v)$ is uniform on it. It lies in the box $[0, f(\mathbf m)^{1/(d+1)}] \times \prod_i [v_i^-, v_i^+]$, $v_i^\pm = \pm\sup\pm(x_i - m_i) f(\mathbf x)^{1/(d+1)}$. `MultivariateRatioUniforms::new(pdf, mode)` finds those suprema by a derivative-free search (coordinate and random directions with an adaptive step, from several starting points, with a 1 % margin) or takes the box from you (`with_bounds`). The acceptance rate falls with the dimension: 27 % for the normal density at $d = 3$ and about 7 % at $d = 5$.

### Numerical inversion by polynomial interpolation

When only the density is known, the distribution function is built from it: the integral of the density over each interval, by adaptive Gauss-Legendre quadrature. On an interval $[a, b]$ of mass $M$, take the Chebyshev-Lobatto points $x_j$, find the probabilities $s_j = \int_a^{x_j} f / M$ at them, and interpolate $x$ as a polynomial in $s$ through $(s_j, x_j)$ (Newton's form, degree 5 by default). The interval is accepted when the polynomial inverts the integral to within $\varepsilon/2$ of the whole mass at three interior points, and otherwise halved. The result is the same table as before, built from the density alone (Derflinger, Hörmann and Leydold's PINV). `FastGeneratorInversion` is this method with a location and a scale.

## Implementation

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:alias}}
```

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:tdr}}
```

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:hinv}}
```

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:srou}}
```

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:pinv}}
```

```rust,ignore
{{#include ../../../crates/random/src/sampling.rs:fgi}}
```

- `TransformedDensityRejection::new(pdf, dpdf, domain, center)` takes the density and its derivative (not of its logarithm), the interval and a point near the mode. The density need not be normalised. A density that is visibly not log-concave at the construction points is refused. Between them log-concavity is assumed, as in UNU.RAN.
- `NumericalInverseHermite::new(cdf, pdf, domain, center, u_resolution)`; `ppf` gives the quantile function, `rvs` the variates and `u_error` the measured error.
- `qrvs_sobol` on `NumericalInverseHermite` and `DiscreteGuideTable` turns the first points of a Sobol sequence into variates (SciPy's `qrvs`): inversion keeps the low discrepancy of the sequence, which rejection cannot. The 4096 variates of the standard normal that it gives have a Kolmogorov-Smirnov distance below $5 \times 10^{-4}$ from the normal distribution, against about $0.01$ for as many random ones.
- `MultivariateRatioUniforms::new(pdf, mode)` samples a unimodal density in any dimension (a correlated normal in 3-D reproduces its mean and covariance and its marginals pass Kolmogorov-Smirnov tests); `SimpleRatioUniforms::new(pdf, mode, domain)` needs the mode; `NumericalInversePolynomial::new(pdf, domain, center, order, u_resolution)` needs only the density (`ppf`, `cdf`, `rvs`, `qrvs_sobol`, `u_error`, `area`); `FastGeneratorInversion::new(pdf, domain, center, loc, scale)` is its order-5, $10^{-12}$ form with `ppf`, `cdf`, `rvs` and `support`, and `lib_jsl_statistics::distributions::fast_generator_inversion(&dist)` builds one from any distribution object (the centre is its median). SciPy's `FastGeneratorInversion` chooses its own method for each distribution; here it is always polynomial inversion. The other UNU.RAN generators are not implemented.
- Discrete distributions are given by a probability vector over $0, \dots, n - 1$, not by a SciPy distribution object.

## In practice

The numerical inversion is compared with SciPy's `NumericalInverseHermite` (`book/generator/data/make_smp230_refs.py`), both at the resolution $10^{-12}$: the number of intervals, the largest u-error over a grid, and the largest error of the quantile function against the exact one over 999 probabilities.

<p class="caption" id="tab-9-5"><strong>Table 9.5.</strong> Hermite inversion against SciPy's.</p>

{{#include ../generated/random/smp230_hinv.md}}

The library's table has 17–33 % more intervals, because it halves each interval until the criterion at its middle is met with a tolerance of $\varepsilon/2$, which brings its largest u-error to half the resolution ($5 \times 10^{-13}$, against SciPy's $9 \times 10^{-13}$). The quantile functions agree with the exact ones to about $10^{-11}$ in both.

Polynomial inversion is compared in the same way with `NumericalInversePolynomial` at order 5 (`book/generator/data/make_smp234_refs.py`); the library is given only the density:

<p class="caption" id="tab-9-5b"><strong>Table 9.5b.</strong> Polynomial inversion against SciPy's.</p>

{{#include ../generated/random/smp234_pinv.md}}

The library's tables have about 50 % more intervals than SciPy's, again because the acceptance test is stricter (three points, $\varepsilon/2$), and its u-error is about half of SciPy's. The samplers are checked by their output. The Kolmogorov-Smirnov distance of 200,000 variates from the exact distribution function, against the 5 % critical value $1.628/\sqrt n$:

<p class="caption" id="tab-9-6"><strong>Table 9.6.</strong> Goodness of fit of the continuous samplers.</p>

{{#include ../generated/random/smp230_continuous.md}}

and the simple ratio of uniforms, polynomial inversion and the fast generator:

<p class="caption" id="tab-9-6b"><strong>Table 9.6b.</strong> Goodness of fit of the 2.34 samplers.</p>

{{#include ../generated/random/smp234_checks.md}}

and a chi-square test of the two discrete samplers on a Poisson(5) distribution truncated at 20:

<p class="caption" id="tab-9-7"><strong>Table 9.7.</strong> Goodness of fit of the discrete samplers.</p>

{{#include ../generated/random/smp230_discrete.md}}

All the tests are passed, at a single seed. They show that the samplers are not grossly wrong, not that they are exact: for that, the properties of the construction (the hat bounds the density at every construction point and between them, by concavity) and the unit tests, which repeat these checks with other seeds and densities, are the evidence.

**Strengths**

- One interface for any distribution with an evaluable density or distribution function.
- Exact rejection and alias sampling, with a hat that adapts to the density.
- Inversion to a chosen resolution, with the quantile function as a by-product, so that the variates can be generated by quasi-random sequences or antithetic pairs.

**Weaknesses**

- Rejection needs log-concavity, which is checked only at the construction points.
- Inversion needs the distribution function as well as the density, and an interval or tails that can be cut.
- Polynomial inversion integrates the density numerically, which is slower to set up than Hermite inversion when a distribution function is available, and it assumes a density continuous enough for the interpolation to converge. The simple ratio of uniforms accepts about 70 %. None of the generators handles multivariate densities.

## Exercises

1. Show that the alias method returns outcome $k$ with probability $p_k$.
2. Show that the expected number of trials of transformed density rejection is the area under the hat divided by the area under $f$.
3. Prove that if $\log f$ is concave then the minimum of its tangent lines lies above it.
4. Show that the ratio-of-uniforms region for the standard normal density $f(x) = e^{-x^2/2}$ is bounded by $u \le 1$ and $|v| \le \sqrt{2/e}$, and find the probability that a point of the rectangle is accepted.
5. Why does the Hermite cubic through $(F_i, x_i)$ and $(F_{i+1}, x_{i+1})$ with the slopes $1/f(x_i)$ and $1/f(x_{i+1})$ have an error of order $h^4$ for smooth $f$?
6. A density is log-concave on $(0, \infty)$ but $\log f$ has slope $0$ at a construction point and the domain is infinite on the right. What goes wrong with the tail of the hat?

<details>
<summary>Hints and answers</summary>

1. Each column has probability $1/n$. Outcome $k$ gets $q'_k/n$ from the column that holds it, where $q'_k$ is the value left after the pairings, and $(1 - q_s)/n$ from each column $s$ that has $k$ as its alias. Each pairing that makes $k$ an alias lowered its value by exactly $1 - q_s$, so $q'_k + \sum_s(1 - q_s) = q_k$ (the value it started with), and the total for $k$ is $q_k/n = p_k$.
2. Each trial draws $x$ from the density $h/\int h$ and accepts with probability $f(x)/h(x)$. The probability of acceptance per trial is $\int h\cdot\frac{f}{h}/\int h = \int f/\int h$, and the number of trials until the first acceptance is geometric with that mean's reciprocal.
3. $\log f(y) \le \log f(x_i) + s_i(y - x_i)$ for every $y$ and every $i$, by concavity, so $\log f$ is below each tangent and hence below their minimum; exponentiate.
4. $u \le \sqrt f \le 1$, and $|v| = u|x| \le |x|\sqrt{f(x)} = |x|e^{-x^2/4}$, whose maximum is $\sqrt{2/e}$ at $x = \sqrt2$. The region's area is $\int \tfrac12 f = \tfrac12\sqrt{2\pi}$ and the rectangle's is $2\sqrt{2/e}$, so the acceptance probability is $\tfrac12\sqrt{2\pi}/(2\sqrt{2/e}) = \sqrt{\pi e}/4 \approx 0.73$.
5. The cubic Hermite interpolant of a function $g$ with four continuous derivatives on an interval of length $h$ has error at most $h^4\max|g^{(4)}|/384$. Here $g = x(u)$, whose fourth derivative with respect to $u$ is finite where $f$ is positive and smooth, and $h$ is the interval's length in $u$, which is about $f\,\Delta x$.
6. The tangent there is horizontal, so the hat is constant to the right of that point and its area is infinite: the construction must continue outward until the slope is negative.

</details>

## Further reading

- A. J. Walker, "New fast method for generating discrete random numbers with arbitrary frequency distributions", *Electronics Letters* 10 (1974) 127–128; "An efficient method for generating discrete random variables with general distributions", *ACM Transactions on Mathematical Software* 3 (1977) 253–256.
- M. D. Vose, "A linear algorithm for generating random numbers with a given distribution", *IEEE Transactions on Software Engineering* 17 (1991) 972–975.
- W. R. Gilks and P. Wild, "Adaptive rejection sampling for Gibbs sampling", *Applied Statistics* 41 (1992) 337–348.
- W. Hörmann, "A rejection technique for sampling from T-concave distributions", *ACM Transactions on Mathematical Software* 21 (1995) 182–193.
- A. J. Kinderman and J. F. Monahan, "Computer generation of random variables using the ratio of uniform deviates", *ACM Transactions on Mathematical Software* 3 (1977) 257–260.
- W. Hörmann and J. Leydold, "Continuous random variate generation by fast numerical inversion", *ACM Transactions on Mathematical Software* 29 (2003) 405–420.
- W. Hörmann, J. Leydold and G. Derflinger, *Automatic Nonuniform Random Variate Generation*, Springer, 2004.
