"""Reference results for release 2.22.0: LU fill under SuperLU's column orderings (COLAMD,
minimum degree on A + A^T, natural), CG iteration counts with no preconditioner and with Jacobi,
and a dense reference implementation of IC(0), from SciPy 1.17.1.

    python book/generator/data/make_dir222_refs.py > book/generator/data/dir222_reference.txt

The matrices are built by formula (the generator builds the same ones).
"""

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla


def out(name, *lists):
    print(name + "|" + ";".join(",".join(repr(float(v)) for v in np.ravel(l)) for l in lists))


def grid(m, east=-1.0, west=-1.0, north=-1.0, south=-1.0, centre=4.0):
    """The 5-point stencil on an m x m grid, row-major."""
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(m):
            k = i * m + j
            for ok, kk, v in ((True, k, centre), (j + 1 < m, k + 1, east), (j > 0, k - 1, west),
                              (i + 1 < m, k + m, north), (i > 0, k - m, south)):
                if ok:
                    rows.append(k); cols.append(kk); vals.append(v)
    return sparse.csr_array((vals, (rows, cols)), shape=(m * m, m * m))


def grid3(k):
    """The 7-point stencil on a k x k x k grid."""
    rows, cols, vals = [], [], []
    for x in range(k):
        for y in range(k):
            for z in range(k):
                p = (x * k + y) * k + z
                rows.append(p); cols.append(p); vals.append(6.0)
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    a, b, c = x + dx, y + dy, z + dz
                    if 0 <= a < k and 0 <= b < k and 0 <= c < k:
                        rows.append(p); cols.append((a * k + b) * k + c); vals.append(-1.0)
    return sparse.csr_array((vals, (rows, cols)), shape=(k ** 3, k ** 3))


def random_unsymmetric(n, per_row, seed):
    """A random unsymmetric pattern from a 64-bit LCG (the generator uses the same)."""
    state = [seed]

    def nxt():
        state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & (2 ** 64 - 1)
        return state[0] >> 33

    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i); cols.append(i); vals.append(4.0 + nxt() % 7)
        for _ in range(per_row):
            j = nxt() % n
            v = ((nxt() % 8) + 1) / 8.0 * (-1.0 if nxt() % 2 else 1.0)
            rows.append(i); cols.append(j); vals.append(v)
    return sparse.csr_array((vals, (rows, cols)), shape=(n, n))


def fill(a, spec):
    lu = sla.splu(a.tocsc(), permc_spec=spec)
    return lu.L.nnz + lu.U.nnz


# LU fill (nnz of L + U) under SuperLU's orderings.
matrices = {
    "laplacian 40": grid(40),
    "convdiff 40": grid(40, -0.7, -1.3, -0.9, -1.1),
    "laplacian 3d 14": grid3(14),
    "random 3000": random_unsymmetric(3000, 3, 222),
    "random 3000 dense": random_unsymmetric(3000, 6, 223),
}
for name, a in matrices.items():
    out(f"fill {name}", [fill(a, s) for s in ("NATURAL", "COLAMD", "MMD_AT_PLUS_A", "MMD_ATA")])

# Fill against grid size, for the nested dissection scaling table.
# (COLAMD, whose fill is twice as large, only up to 400 x 400.)
for m in (50, 100, 200, 400, 800):
    a = grid(m)
    out(f"fill grid {m}", [fill(a, "COLAMD") if m <= 400 else float("nan"), fill(a, "MMD_AT_PLUS_A")])

# CG iterations to rtol 1e-10 with no preconditioner and with Jacobi, on SPD matrices.
spd = {
    "laplacian 60": grid(60),
    "laplacian 100": grid(100),
    "anisotropic 80": grid(80, -1.0, -1.0, -0.01, -0.01, centre=2.02),
    "laplacian 3d 20": grid3(20),
}
for name, a in spd.items():
    n = a.shape[0]
    b = np.sin(0.3 * np.arange(n))
    counts = []
    for M in (None, sparse.diags_array(1.0 / a.diagonal())):
        it = [0]
        x, info = sla.cg(a, b, rtol=1e-10, M=M, maxiter=10 * n, callback=lambda _: it.__setitem__(0, it[0] + 1))
        counts.append(it[0])
    out(f"cg {name}", counts)


def ic0_dense(a):
    """The textbook IC(0): the Cholesky recurrences restricted to the pattern of the lower
    triangle of A."""
    A = a.toarray()
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            if A[i, j] == 0.0:
                continue
            s = A[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    return L


a = grid(20)
n = a.shape[0]
b = np.cos(0.17 * np.arange(n))
L = ic0_dense(a)
out("ic0 grid 20", np.linalg.solve(L.T, np.linalg.solve(L, b)), [np.count_nonzero(L)])
