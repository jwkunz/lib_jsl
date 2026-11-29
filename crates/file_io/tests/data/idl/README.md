# IDL save files used by the tests

The `.sav` files are copied unchanged from SciPy's test suite (`scipy/io/tests/data`), which is
distributed under the BSD 3-clause licence (Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy
Developers). `readsav_reference.txt` is written by `book/generator/data/make_idl_refs.py` from
SciPy's `readsav`: for each file the variable names, and the number and FNV-1a hash of the values
SciPy returns, flattened as described there.
