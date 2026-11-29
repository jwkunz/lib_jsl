| Archive | Written by | Members the library reads identically to NumPy | NumPy reads the library's archive |
|---|---:|---:|---:|
| `numpy_exotic.npz` | `np.savez` of a big-endian `>i4`, a Fortran-order array and a `float16` array | 3 of 3 | — |
| `numpy_savez_compressed.npz` | `np.savez_compressed`: deflated | 6 of 6 | — |
| `numpy_savez_named.npz` | `np.savez(f, **arrays)`: stored, six dtypes and shapes including a scalar | 6 of 6 | — |
| `numpy_savez_positional.npz` | `np.savez(f, a, b, c)`: members `arr_0`, `arr_1`, `arr_2` | 3 of 3 | — |
| `python_descriptors.npz` | `zipfile` to a stream that cannot seek: a data descriptor after each deflated member | 2 of 2 | — |
| `library_savez.npz` | the library, `npz_encode(.., false)` | — | yes |
| `library_savez_compressed.npz` | the library, `npz_encode(.., true)` | — | yes |
| `library_zip64.npz` | the library, `npz_encode_zip64`: ZIP64 records on every member and the directory | — | yes |
