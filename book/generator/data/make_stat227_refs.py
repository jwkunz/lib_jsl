"""SciPy references for release 2.27.0: Dunnett's confidence intervals (DunnettResult
.confidence_interval), the same data as make_mv214_refs.py. SciPy's critical value is a root of a
quasi-Monte Carlo estimate (its tolerance is 1e-3), so each case is computed with two seeds, which
shows the noise of the reference itself. Writes stat227_reference.txt."""
import numpy as np
from scipy import stats

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

control = np.array([7.40, 8.50, 7.20, 8.24, 9.84, 8.32])
drug_a = np.array([9.76, 8.80, 7.68, 9.36])
drug_b = np.array([12.80, 9.68, 12.16, 9.20, 10.55])
for alt in ["two-sided", "greater", "less"]:
    for level in (0.95, 0.9):
        runs = []
        for seed in (1, 2):
            r = stats.dunnett(drug_a, drug_b, control=control, alternative=alt, rng=seed)
            ci = r.confidence_interval(confidence_level=level)
            runs.append(np.concatenate([ci.low, ci.high]))
        put(f"dunnett ci {alt} {level}", runs[0], runs[1])
open("stat227_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
