"""SciPy references for release 2.30.0: numerical inversion of a distribution function by cubic
Hermite interpolation (scipy.stats.sampling.NumericalInverseHermite). Writes smp230_reference.txt:
for each distribution the number of intervals, SciPy's u-error and the largest error of its
quantile function against the exact one over a grid of 999 probabilities."""
import numpy as np
from scipy import stats
from scipy.stats.sampling import NumericalInverseHermite

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

u = np.arange(1, 1000) / 1000.0
for name, dist in [("norm", stats.norm()), ("gamma 2.5", stats.gamma(2.5)), ("beta 2.5 1.5", stats.beta(2.5, 1.5)), ("expon", stats.expon()), ("lognorm 0.5", stats.lognorm(0.5))]:
    gen = NumericalInverseHermite(dist, order=3, u_resolution=1e-12)
    exact = dist.ppf(u)
    err = np.max(np.abs(gen.ppf(u) - exact) / np.maximum(1.0, np.abs(exact)))
    put(f"hinv {name}", [gen.intervals, gen.u_error(100000)[0], err], [dist.ppf(0.5)])
open("smp230_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
