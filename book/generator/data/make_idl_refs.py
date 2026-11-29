"""SciPy's reading of IDL save files, for release 2.23.0.

Copies the .sav files of SciPy's own test suite (scipy/io/tests/data, BSD-licensed) into
crates/file_io/tests/data/idl and writes readsav_reference.txt beside them, one line per file:

    name <TAB> variable names <TAB> count <TAB> FNV-1a hash of the values

The count and hash are over a flattened form of everything `readsav` returns (see `flatten`),
which the library's tests and the book generator build the same way from its own parse.

    python book/generator/data/make_idl_refs.py
"""

import os
import shutil
import struct
import warnings

import numpy as np
import scipy.io
from scipy.io import readsav
from scipy.io._idl import Pointer

src = os.path.join(os.path.dirname(scipy.io.__file__), "tests", "data")
dst = os.path.join(os.path.dirname(__file__), "..", "..", "..", "crates", "file_io", "tests", "data", "idl")
os.makedirs(dst, exist_ok=True)


def flatten(v, out):
    """Appends a flat numeric description of `v`: a type tag, the shape, then the contents."""
    if v is None:
        out.append(0.0)
    elif isinstance(v, np.ndarray) and v.dtype.names is not None:
        # a structure array
        out += [3.0, float(v.ndim), *map(float, v.shape), float(v.size), float(len(v.dtype.names))]
        for rec in v.reshape(-1):
            for name in v.dtype.names:
                flatten(rec[name], out)
    elif isinstance(v, np.ndarray) and v.dtype == object:
        items = v.reshape(-1)
        if all(isinstance(x, (bytes, str)) for x in items):
            out += [2.0, float(v.ndim), *map(float, v.shape), float(v.size)]
            for x in items:
                b = x if isinstance(x, bytes) else x.encode("latin1")
                out += [float(len(b)), *map(float, b)]
        else:
            out += [4.0, float(v.ndim), *map(float, v.shape), float(v.size)]
            for x in items:
                flatten(x, out)
    elif isinstance(v, (bytes, str)):
        b = v if isinstance(v, bytes) else v.encode("latin1")
        out += [2.0, 0.0, 1.0, float(len(b)), *map(float, b)]
    else:
        a = np.asarray(v)
        out += [1.0, float(a.ndim), *map(float, a.shape), float(a.size)]
        flat = a.reshape(-1)
        if np.iscomplexobj(flat):
            out += [float(x) for x in flat.real] + [float(x) for x in flat.imag]
        else:
            out += [float(x) for x in flat]


lines = []
for name in sorted(f for f in os.listdir(src) if f.endswith(".sav")):
    shutil.copy(os.path.join(src, name), os.path.join(dst, name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = readsav(os.path.join(src, name), python_dict=True)
        except Exception as e:  # the files SciPy itself cannot read
            lines.append(f"{name}\t!\t{e}")
            continue
    out = []
    names = list(d.keys())
    for k in names:
        flatten(d[k], out)
    # FNV-1a over the little-endian bytes of every value: equal only if every value is bit-for-bit equal.
    h = 0xCBF29CE484222325
    for x in out:
        for byte in struct.pack("<d", x):
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    lines.append(f"{name}\t{' '.join(names)}\t{len(out)}\t{h:016x}")
open(os.path.join(dst, "readsav_reference.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(l[:110] for l in lines))
