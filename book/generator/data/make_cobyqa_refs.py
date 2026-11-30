"""SciPy references for release 2.45.0: minimize(method='COBYQA') on the three constrained problems of
make_opt216_refs.py. Appends `<name> cobyqa` lines to opt216_reference.txt (replacing earlier ones)."""
import numpy as np
from scipy.optimize import minimize, rosen

problems = {
    "tutorial": (lambda x: x[0] * x[1], [{"type": "ineq", "fun": lambda x: 1 - x[0] ** 2 - x[1] ** 2}, {"type": "ineq", "fun": lambda x: x[1]}], [1.0, 1.0]),
    "rosendisc": (rosen, [{"type": "ineq", "fun": lambda x: 1.5 - x[0] ** 2 - x[1] ** 2}], [-1.0, 0.0]),
    "hs071": (lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
              [{"type": "ineq", "fun": lambda x: np.prod(x) - 25.0}, {"type": "eq", "fun": lambda x: np.sum(x ** 2) - 40.0}]
              + [{"type": "ineq", "fun": (lambda i: lambda x: x[i] - 1.0)(i)} for i in range(4)]
              + [{"type": "ineq", "fun": (lambda i: lambda x: 5.0 - x[i])(i)} for i in range(4)], [1.0, 5.0, 5.0, 1.0]),
}
path = "data/opt216_reference.txt"
lines = [l for l in open(path).read().splitlines() if " cobyqa|" not in l]
for name, (f, cons, x0) in problems.items():
    r = minimize(f, x0, method="COBYQA", constraints=cons, options={"final_tr_radius": 1e-8})
    row = lambda v: ",".join(repr(float(t)) for t in np.ravel(v))
    lines.append(f"{name} cobyqa|{row(r.x)};{row([r.fun, r.nfev, r.maxcv])}")
open(path, "w").write("\n".join(lines) + "\n")
