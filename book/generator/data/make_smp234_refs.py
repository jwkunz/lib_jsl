"""SciPy references for release 2.34.0: numerical inversion of a density by polynomial interpolation
(scipy.stats.sampling.NumericalInversePolynomial). Writes smp234_reference.txt: for each distribution
the number of intervals, SciPy's u-error and the largest error of its quantile function against the
exact one over a grid of 999 probabilities. Run: python3 make_smp234_refs.py."""
import numpy as np
from scipy import stats
from scipy.stats.sampling import NumericalInversePolynomial

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

u = np.arange(1, 1000) / 1000.0
for name, dist in [("norm", stats.norm()), ("gamma 2.5", stats.gamma(2.5)), ("beta 2.5 1.5", stats.beta(2.5, 1.5)), ("expon", stats.expon()), ("lognorm 0.5", stats.lognorm(0.5)), ("t 5", stats.t(5))]:
    gen = NumericalInversePolynomial(dist, order=5, u_resolution=1e-12)
    exact = dist.ppf(u)
    err = np.max(np.abs(gen.ppf(u) - exact) / np.maximum(1.0, np.abs(exact)))
    put(f"pinv {name}", [gen.intervals, gen.u_error(100000)[0], err], [dist.ppf(0.5)])
open("smp234_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
