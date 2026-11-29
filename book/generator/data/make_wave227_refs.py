"""SciPy references for release 2.27.0: the spheroidal radial functions of the second kind
(pro_rad2, obl_rad2) with the first kind and the derivatives, so that the Wronskian residual of
SciPy's own values can be computed. Writes wave227_reference.txt."""
import numpy as np
from scipy import special

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

prolate = [(0, 0, 1.0, 1.5), (0, 3, 2.0, 1.2), (1, 2, 0.5, 3.0), (2, 4, 3.5, 1.05), (3, 3, 8.0, 1.3), (0, 1, 15.0, 1.01), (4, 7, 2.5, 1.5), (2, 2, 20.0, 2.0)]
oblate = [(0, 0, 1.0, 0.5), (0, 3, 2.0, 1.2), (1, 2, 0.5, 3.0), (2, 4, 3.5, 0.05), (3, 3, 8.0, 0.3), (0, 1, 15.0, 0.01)]
for kind, cases, rad1, rad2 in (("prolate", prolate, special.pro_rad1, special.pro_rad2), ("oblate", oblate, special.obl_rad1, special.obl_rad2)):
    for (m, n, c, x) in cases:
        r1, r1p = rad1(m, n, c, x)
        r2, r2p = rad2(m, n, c, x)
        put(f"{kind} {m} {n} {c} {x}", [r2, r2p, r1, r1p])
open("wave227_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
