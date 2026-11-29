"""SciPy references for release 2.28.0: the furthest-site Delaunay triangulation, quadratic
assignment with partial matches, and trust-constr on a constrained problem.
Writes rel228_reference.txt."""
import numpy as np
from scipy.spatial import Delaunay

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

rng = np.random.default_rng(228)
for d, n in [(2, 25), (3, 18)]:
    pts = rng.uniform(size=(n, d))
    t = Delaunay(pts, furthest_site=True)
    simplices = np.sort(t.simplices, axis=1)
    order = np.lexsort(simplices.T[::-1])
    put(f"furthest {d}", pts, simplices[order], [len(t.simplices)])

# Seeded quadratic assignment (barycentre start, so deterministic).
from scipy.optimize import quadratic_assignment
for n, seeds in [(12, [[0, 3], [5, 1], [9, 9]]), (20, [[2, 7], [4, 4], [11, 0], [15, 19], [18, 12]])]:
    a = rng.integers(0, 10, (n, n)).astype(float)
    b = rng.integers(0, 10, (n, n)).astype(float)
    for maximize in (False, True):
        r = quadratic_assignment(a, b, method="faq", options={"partial_match": np.array(seeds), "maximize": maximize})
        put(f"qap {n} {maximize}", a, b, np.array(seeds), r.col_ind, [r.fun, r.nit])

open("rel228_reference.txt", "w").write("\n".join(out) + "\n")
print(len(out), "cases")
