"""SciPy references for release 2.29.0: complex sparse matrices. A complex symmetric
(Helmholtz-like) matrix and a Hermitian positive definite one, built by formula (the generator
builds the same): spsolve, cg, gmres and bicgstab results with their iteration counts, and the
norms of a product and an adjoint. Writes cs229_reference.txt."""
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla

out = []
def put(key, *lists):
    out.append(key + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))

def laplacian(m):
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(m):
            k = i * m + j
            rows.append(k); cols.append(k); vals.append(4.0)
            for ok, kk in ((j + 1 < m, k + 1), (j > 0, k - 1), (i + 1 < m, k + m), (i > 0, k - m)):
                if ok:
                    rows.append(k); cols.append(kk); vals.append(-1.0)
    return sparse.csr_array((vals, (rows, cols)), shape=(m * m, m * m))

def rhs(n):
    return np.array([complex(((i * 7) % 11) - 5, ((i * 3) % 5) - 2) for i in range(n)])

def count(solver, a, b, **kw):
    it = [0]
    x, info = solver(a, b, callback=lambda *_: it.__setitem__(0, it[0] + 1), **kw)
    return x, it[0], info

# Complex symmetric matrix.
m = 30
n = m * m
a = (laplacian(m) + (1.5 + 0.8j) * sparse.eye_array(n)).tocsc()
b = rhs(n)
x_lu = sla.spsolve(a, b)
put("helmholtz spsolve", x_lu.real, x_lu.imag)
for name, solver, kw in (("gmres", sla.gmres, dict(restart=30, rtol=1e-8, callback_type="pr_norm")), ("bicgstab", sla.bicgstab, dict(rtol=1e-8))):
    x, its, info = count(solver, a, b, **kw)
    put(f"helmholtz {name}", [its, info], [np.linalg.norm(x - x_lu) / np.linalg.norm(x_lu)])

# Hermitian positive definite: H = B^H B + I with a banded complex B.
n = 200
rows, cols, vals = [], [], []
for i in range(n):
    rows.append(i); cols.append(i); vals.append(2.0)
    if i + 1 < n:
        rows.append(i); cols.append(i + 1); vals.append(-0.5 + 0.7j)
        rows.append(i + 1); cols.append(i); vals.append(0.3 - 0.2j)
B = sparse.csr_array((vals, (rows, cols)), shape=(n, n), dtype=complex)
H = (B.conj().T @ B + sparse.eye_array(n)).tocsc()
b = rhs(n)
x_lu = sla.spsolve(H, b)
put("hpd spsolve", x_lu.real, x_lu.imag)
x, its, info = count(sla.cg, H, b, rtol=1e-10)
put("hpd cg", [its, info], [np.linalg.norm(x - x_lu) / np.linalg.norm(x_lu)])
# Norms of a product and an adjoint.
P = B @ B.conj().T
put("product", [abs(P).sum(), P.nnz], [np.linalg.norm(P.toarray())])
open("cs229_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(l[:120] for l in out))
