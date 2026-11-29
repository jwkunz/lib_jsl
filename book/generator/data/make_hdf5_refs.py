"""Writes hdf5_reference.txt: for each numeric dataset of the HDF5 test files, as h5py reads it,
"file path count sum_of_values sum_of_index_weighted_values". Run: python3 make_hdf5_refs.py."""
import h5py, numpy as np, os
d = os.path.join(os.path.dirname(__file__), '../../../crates/file_io/tests/data/hdf5')
lines = []
for fn in ['basic.h5', 'nc4.nc', 'nc4_many.nc', 'dense.h5', 'layout4.h5']:
    with h5py.File(os.path.join(d, fn)) as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in 'iuf' and obj.size > 0:
                a = np.asarray(obj[()], dtype=np.float64).ravel()
                w = float(np.sum(a * (np.arange(a.size) % 7 + 1)))
                lines.append(f"{fn} {name} {a.size} {float(a.sum())!r} {w!r}")
        f.visititems(visit)
open(os.path.join(os.path.dirname(__file__), 'hdf5_reference.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
