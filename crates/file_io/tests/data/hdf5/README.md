# Test files for the HDF5 reader

- `basic.h5`, `latest.h5`, `nc4.nc`, `nc4_many.nc`, `dense.h5`, `deep_btree.h5`, `layout4.h5`,
  `layout4_ext.h5`, `matlab73.mat`: written by h5py and netCDF4 for these tests (`matlab73.mat` gives
  an h5py file MATLAB's layout).
- `matio_test_file_hdf5.mat`, `matio_test_le_hdf5.mat`: MATLAB 7.3 MAT-files written by MATLAB (R2019,
  Platform GLNXA64), from the `share/` directory of the matio project
  (<https://github.com/tbeu/matio>, BSD-2-Clause, Copyright 2015-2026 The matio contributors,
  2005-2014 Christopher C. Hulbert).

- `extensible.h5`, `ea_paged.h5.z` (zlib-compressed), `layout5_huge.h5`, `variants.h5` and the `unsupported_*.h5` files: written by `make_extensible.py` (h5py with HDF5 2.0): extensible arrays, layout version 5, LZF, array and committed datatypes, fill values, and storage the reader names in an error.
