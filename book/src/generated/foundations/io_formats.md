| Format | Contents | Library reads SciPy's file | SciPy reads the library's file |
|---|---:|---:|---:|
| Matrix Market, coordinate real general | 30 × 20, 60 entries | yes | yes |
| Matrix Market, coordinate real symmetric | 12 × 12, lower triangle stored | yes | yes |
| Matrix Market, array real general | 4 × 5 dense | yes | yes |
| Matrix Market, coordinate complex general | 6 × 6 | yes | yes |
| Harwell-Boeing (RUA) | 30 × 20, 60 entries | yes | yes |
| MATLAB level 5 | 9 variables: double, complex, int16, logical, char, sparse, cell, struct, 3-D | yes | yes |
| MATLAB level 5, compressed | 9 variables: double, complex, int16, logical, char, sparse, cell, struct, 3-D | yes | yes |
| MATLAB level 4 | 7 variables: double, complex, int16, single, char, real and complex sparse | yes | yes |
| IDL save file | SciPy's 47 test files: scalars of every type, arrays to 8-D, strings, structures, pointers, compressed | 47 of 47 identical to `readsav` | (SciPy has no writer) |
| HDF5 (h5py, netCDF4) | Numeric datasets: contiguous, chunked with deflate and shuffle (old and new chunk indexes), big-endian, scalar, nested groups, dense links, NetCDF-4 | 56 of 56 identical to h5py | (read-only) |
| NumPy .npz (`savez`, `savez_compressed`, data descriptors, big-endian, Fortran order, half precision) | 5 archives, 20 members | 20 of 20 members identical to what `numpy.load` returns | yes (stored); yes (deflated); yes (ZIP64 records) |
| NetCDF-3 classic | unlimited dimension, 3 record and 1 fixed variable, attributes | yes | yes |
| Fortran unformatted, 4-byte markers | 3 records: int32, float64, float32 | yes | yes |
| ARFF | 5 attributes (nominal and numeric), missing values | yes | (SciPy has no writer) |
