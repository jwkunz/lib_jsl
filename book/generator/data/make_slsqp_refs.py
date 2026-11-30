"""SciPy references for release 2.48.0: minimize(method='SLSQP') on the three constrained problems of
make_opt216_refs.py (derivatives of the constraints by finite differences, as the library's problem
definitions have none). Appends `<name> slsqp` lines to opt216_reference.txt (replacing earlier ones)."""
import numpy as np
from scipy.optimize import minimize, rosen, rosen_der

problems = {
    "tutorial": (lambda x: x[0] * x[1], lambda x: np.array([x[1], x[0]]), [{"type": "ineq", "fun": lambda x: 1 - x[0] ** 2 - x[1] ** 2}, {"type": "ineq", "fun": lambda x: x[1]}], [1.0, 1.0]),
    "rosendisc": (rosen, rosen_der, [{"type": "ineq", "fun": lambda x: 1.5 - x[0] ** 2 - x[1] ** 2}], [-1.0, 0.0]),
    "hs071": (lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2], lambda x: np.array([x[3] * (2 * x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1, x[0] * (x[0] + x[1] + x[2])]),
              [{"type": "ineq", "fun": lambda x: np.prod(x) - 25.0}, {"type": "eq", "fun": lambda x: np.sum(x ** 2) - 40.0}]
              + [{"type": "ineq", "fun": (lambda i: lambda x: x[i] - 1.0)(i)} for i in range(4)]
              + [{"type": "ineq", "fun": (lambda i: lambda x: 5.0 - x[i])(i)} for i in range(4)], [1.0, 5.0, 5.0, 1.0]),
}
path = "data/opt216_reference.txt"
lines = [l for l in open(path).read().splitlines() if " slsqp|" not in l]
row = lambda v: ",".join(repr(float(t)) for t in np.ravel(v))
for name, (f, jac, cons, x0) in problems.items():
    r = minimize(f, x0, jac=jac, method="SLSQP", constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    lines.append(f"{name} slsqp|{row(r.x)};{row([r.fun, r.nit, r.nfev])}")
open(path, "w").write("\n".join(lines) + "\n")
