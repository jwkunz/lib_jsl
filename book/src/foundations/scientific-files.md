# Scientific data files: Matrix Market, MATLAB, IDL, HDF5, Harwell-Boeing, NetCDF, Fortran and ARFF

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Exchange matrices and labelled arrays with MATLAB, Fortran programs, climate and ocean models, sparse-matrix collections and machine-learning tools, in the formats `scipy.io` reads and writes |
| **Devised by** | Ronald Boisvert, Roldan Pozo and Karin Remington (1996), Matrix Market; Iain Duff, Roger Grimes and John Lewis (1989), the Harwell-Boeing collection; The MathWorks, the level-4 and level-5 MAT-files; Research Systems, the makers of IDL, the IDL save file, documented by Craig Markwardt and first read from Python by Thomas Robitaille (2010); Russ Rew and Glenn Davis at Unidata (1990), NetCDF; the University of Waikato (1999), ARFF for Weka |
| **Accuracy** | Values round-trip exactly; SciPy reads every file the library writes, and the library reads every file SciPy writes, including all 47 IDL files of SciPy's test suite, value for value, and the datasets of h5py and netCDF4 files (table below) |
| **Cost** | $O(\text{size})$; compressed MAT-files add deflate's cost |
| **Read first** | [Data files: CSV and NumPy .npy](data-files.md) |
| **API** | [`matrix_market`](../../api/lib_jsl_file_io/matrix_market/index.html) (`mm_decode`, `mm_encode`, `mm_info`, `MatrixMarket`); [`matlab`](../../api/lib_jsl_file_io/matlab/index.html) (`mat_decode`, `mat_encode`, `mat_whos`, `MatValue`); [`matlab4`](../../api/lib_jsl_file_io/matlab4/index.html) (`mat4_decode`, `mat4_encode`, `mat_version`, `mat_decode_any`); [`idl`](../../api/lib_jsl_file_io/idl/index.html) (`idl_decode`, `IdlSave`, `IdlValue`); [`harwell_boeing`](../../api/lib_jsl_file_io/harwell_boeing/index.html) (`hb_decode`, `hb_encode`); [`netcdf`](../../api/lib_jsl_file_io/netcdf/index.html) (`netcdf_decode`, `netcdf_encode`, `NetCdf`); [`fortran`](../../api/lib_jsl_file_io/fortran/index.html) (`fortran_records_decode`, `fortran_records_encode`); [`arff`](../../api/lib_jsl_file_io/arff/index.html) (`arff_decode`, `arff_encode`); [`hdf5`](../../api/lib_jsl_file_io/hdf5/index.html) (`hdf5_decode`, `mat73_decode`, `netcdf4_decode`, `Hdf5File`); each with `read_*_file` and, except for IDL, `write_*_file` |

</div>

## Overview

`scipy.io` reads and writes the file formats that scientific computing has accumulated, and this entry brings them to the library:

- **Matrix Market** (`.mtx`): text files for sparse and dense matrices, the format of the SuiteSparse Matrix Collection and the common currency of sparse linear algebra.
- **MATLAB MAT-files** (levels 4 and 5, `.mat`): binary files of named variables, the way MATLAB saves and loads data.
- **IDL save files** (`.sav`): the binary files of the Interactive Data Language, common in astronomy and solar physics.
- **HDF5** (`.h5`) and the formats built on it: MATLAB v7.3 MAT-files and NetCDF-4, read-only.
- **Harwell-Boeing** (`.hb`, `.rua`): the older fixed-width Fortran format of the original Harwell-Boeing sparse matrix collection.
- **NetCDF-3** (`.nc`): self-describing binary files of named, dimensioned variables with attributes. It is the standard for climate, ocean and atmospheric data.
- **Fortran unformatted sequential files**: the raw binary records Fortran programs write.
- **ARFF** (`.arff`): Weka's text format for machine-learning data sets, with numeric and nominal attributes.

## Where it is used

Scientific data often arrive in the format of the tool that produced them.

- **MATLAB and Fortran codes.** `.mat` files carry results between MATLAB and other languages; Fortran unformatted records carry output from legacy simulations.
- **Climate and ocean science.** NetCDF-4 (built on HDF5) is the standard for gridded temperature, sea level and weather model data.
- **Sparse matrices.** Matrix Market and Harwell-Boeing files are the exchange formats of the sparse-matrix collections used to test solvers.
- **Astronomy and remote sensing.** IDL save files and HDF5 hold images and instrument data.

## History

The Harwell-Boeing collection of sparse test matrices (Duff, Grimes and Lewis, 1989) fixed its storage format in 80-column Fortran records. Ronald Boisvert, Roldan Pozo and Karin Remington at NIST replaced it with the simpler Matrix Market format in 1996. The MathWorks introduced the level-5 MAT-file with MATLAB 5 (1999) and added compression in MATLAB 7. Version 7.3 files are HDF5, a different format altogether, designed by Mike Folk and colleagues at NCSA in the late 1990s and now kept by the HDF Group; NetCDF-4 (2008) is built on it too. The level-4 format is MATLAB 4's: a bare sequence of matrices with no file header.

IDL's SAVE command writes a record-based file whose layout was not publicly documented. Craig Markwardt reverse-engineered the *Unofficial Format Specification*, and Thomas Robitaille's `idlsave` (2010), which became `scipy.io.readsav`, implements it.

NetCDF was designed at Unidata by Russ Rew and Glenn Davis (1990), after NASA's Common Data Format. Its classic format is still the most widely shared. Fortran's record markers date back to the earliest unformatted I/O. The University of Waikato defined ARFF for the Weka machine-learning workbench.

## The idea

### Matrix Market

A banner line declares the object, the format (`coordinate` for sparse triplets, `array` for dense column-major values), the field (`real`, `integer`, `complex`, `pattern`) and the symmetry (`general`, `symmetric`, `skew-symmetric`, `hermitian`). After comment lines and a size line come the entries, with 1-based indices. A symmetric file stores only the lower triangle. A reader rebuilds the rest by mirroring each off-diagonal entry, negating it for skew-symmetric matrices and conjugating it for Hermitian ones.

### MATLAB level-5 files

A 128-byte header ends with a version and the characters `IM`, read as `MI` on a machine of the other byte order. Then come **data elements**: an 8-byte tag (type, byte count) and the data, padded to 8 bytes. Elements of at most 4 bytes pack tag and data into 8 bytes.

A variable is a `miMATRIX` element containing nested elements: the array flags (class, complex, logical), the dimensions, the name, and the data in column-major order. Each part is stored in whatever integer or floating type is smallest. Sparse matrices store their compressed-column arrays, cells and structures store nested `miMATRIX` elements, and `miCOMPRESSED` wraps one `miMATRIX` in a zlib stream.

### MATLAB level-4 files

There is no file header. Each variable has a 20-byte header of five 32-bit integers, then its name and data. The first integer, `MOPT`, is four decimal digits: the byte order (0 for little-endian IEEE, 1 for big-endian; VAX and Cray orders also existed), a reserved zero, the data type (double, single, 32-bit, 16-bit and unsigned 16-bit integers, unsigned byte) and the matrix type (full, text, sparse). The next three are the row and column counts and a flag for complex data, and the last is the length of the name, with its terminating NUL. The data follow in column-major order, the real part and then the imaginary part.

A sparse matrix has no format of its own. It is stored as a full array with one row per non-zero entry and the columns row, column and value, both indices counted from 1. A last row holds the matrix dimensions. A complex sparse matrix has a fourth column, for the imaginary parts, and is recognised by it.

A reader must find the byte order without a header. A valid `MOPT` is at most 5000, so the first integer read in the wrong order is almost always too large or negative: a big-endian `MOPT` of 1000 reads as $-402\,456\,576$ in a little-endian reader.

### IDL save files

The file starts with `SR` and a two-byte format code, then a sequence of records. Each record has a type, the absolute offset of the next record, four unused bytes and a body, so a reader can skip the records it does not need. Everything is big-endian and padded to 32 bits, so that a byte or a 16-bit integer, as a scalar, occupies four bytes.

A `VARIABLE` record holds the name and a *type descriptor*: a type code (byte, integer, long, float, double, complex, string, structure, pointer, object and the unsigned and 64-bit integers), flags for array and structure, and the descriptors that the flags call for.

- An **array descriptor** gives the number of elements, the number of dimensions and the dimensions. IDL's first dimension varies fastest, so NumPy's shape is the dimensions reversed.
- A **structure descriptor** gives the structure's name and its tags, each with a type and its own array or structure descriptor. A structure that has been written before in the same file is described by its name alone.

The data come after a start marker. A structure array is stored element by element, tag by tag.

A pointer is an index into the file's *heap*: a `HEAP_DATA` record holds the value under that index, in the same layout as a variable. The reader collects the heap first and then replaces each pointer, in variables and inside structures, by its target, for any chain of pointers; index 0 is the null pointer. A file written with the `/COMPRESS` keyword has the same records, each body compressed separately with zlib.

### HDF5, MATLAB v7.3 and NetCDF-4

An HDF5 file is a small file system. A superblock (found at offset 0, 512, 1024, … so that a user block can come first, as MATLAB's 512-byte header does) gives the sizes of addresses and lengths and the address of the root group. Every object (a group or a dataset) has an *object header*, a list of messages: a dataspace (the shape), a datatype, a data layout, a filter pipeline, attributes and, for groups, links. Old-style groups keep their members in a B-tree of symbol-table nodes with the names in a *local heap*; new-style groups carry link messages. Groups of the newest format with more than eight links (and objects with more than eight attributes) switch to *dense storage*: the link or attribute messages live in a *fractal heap* (a growing address space of blocks, with objects found by a heap ID) and a version 2 B-tree of heap IDs indexes them by name. A dataset's data are *contiguous*, *compact* (inside the header) or *chunked*: split into blocks that are indexed by offset, in the old format by a B-tree, in the newest by a single chunk, a fixed array, an extensible array or a version 2 B-tree, each block run through the filters, deflate and byte shuffle (which stores the first bytes of every element together, so that deflate sees runs of similar bytes). Variable-length strings and sequences live in a *global heap*, and an element holds only a reference to it.

MATLAB v7.3 writes each variable as one HDF5 object with an attribute `MATLAB_class`, and stores arrays transposed (HDF5 is row-major), so the dimensions are the dataset's reversed. Complex numbers are compounds of `real` and `imag`, sparse matrices are groups with `data`, `ir` and `jc`, cells are datasets of references into a `#refs#` group, and structures are groups of fields. NetCDF-4 marks dimensions as *dimension scales* (datasets with `CLASS = DIMENSION_SCALE`) and gives each variable a `DIMENSION_LIST` attribute of references to them.

### Harwell-Boeing

The header gives the number of 80-column lines in each section, the matrix type (`RUA`: real, unsymmetric, assembled), the dimensions, and Fortran edit descriptors such as `(26I3)` and `(3E25.16)` for the sections. The body is the 1-based compressed-sparse-column pointers, row indices and values, in those fixed-width fields.

### NetCDF-3

The header lists:

- the dimensions, one of which may be unlimited (the record dimension);
- the global attributes;
- the variables, each with its dimensions, attributes, type, size and file offset.

Fixed-size variables follow one after another. Variables along the record dimension are interleaved: record 0 of every record variable, then record 1, and so on. That is what lets a file grow by appending records. Everything is big-endian and padded to 4 bytes. Version 2 widens the offsets to 64 bits.

### Fortran records and ARFF

A Fortran unformatted sequential write frames each record with its byte count, before and after, so a reader can skip records in either direction. ARFF is plain text: `@relation`, one `@attribute` per column, then `@data` with comma-separated rows and `?` for missing values.

## Implementation

```rust,ignore
{{#include ../../../crates/file_io/src/matlab.rs:loadmat}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/matlab4.rs:loadmat4}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/matlab4.rs:savemat4}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/idl.rs:readsav}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/hdf5.rs:hdf5_decode}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/hdf5.rs:mat73_decode}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/hdf5.rs:netcdf4_decode}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/netcdf.rs:netcdf_decode}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/matrix_market.rs:mm_decode}}
```

- The readers take bytes or text, and the writers return them, so they work in memory. `read_*_file` and `write_*_file` wrap them for files.
- Matrix Market and Harwell-Boeing matrices come back as triplets or compressed sparse columns, ready for the library's sparse matrices.
- MATLAB numeric data are returned as `f64` with their class recorded. Values of 64-bit integers beyond $2^{53}$ lose precision. Level-4 variables come back as the same `MatValue` as level-5 ones, and `mat_decode_any` chooses the reader by `mat_version`. `mat4_encode_big_endian` writes the other byte order. The writer of level 4 refuses what level 4 cannot hold: logical arrays, integers other than 32-bit, 16-bit, unsigned 16-bit and unsigned bytes, cells, structures and arrays of more than two dimensions.
- `idl_decode` returns each variable as an `IdlValue`: numbers (as `f64`, with the IDL type recorded; 64-bit integers beyond $2^{53}$ lose precision), strings, structure arrays and, for arrays of pointers, the targets. Arrays have NumPy's shape. Pointers are resolved, and a pointer cycle is an error. Variable names keep their case, and `IdlSave::get` ignores it, as IDL does.
- The IDL reader skips record types it does not use (`COMPILED`, `PROMOTE64`, `SYSTEM_VARIABLE`, `COMMON`) by their next-record offsets, where SciPy fails on some of them. It stops with an error, never a panic, on truncated or damaged files.
- `hdf5_decode` returns the tree of groups and datasets with their attributes; each dataset is an `H5Array` of `H5Value`s in row-major order with its shape and `H5Type`. It reads superblock versions 0 to 3, object headers of versions 1 and 2, symbol-table and link-message groups, compact, contiguous and chunked storage (version 1 B-tree, and since 2.37 the chunk indexes of layout version 4, since 2.47 also extensible arrays and layout version 5), the deflate, shuffle, Fletcher-32 and LZF filters, datatypes committed to the file, array datatypes, fill values for chunks and datasets that were never written, integers and floats of any size and byte order, strings (fixed and variable length), enumerations, compounds, references and variable-length sequences. `mat_decode_any` now reads v7.3 files, with the same `MatValue`s as the other levels, and `netcdf4_decode` returns the classic `NetCdf` (types NetCDF-3 lacks are widened to `f64`; variables in groups below the root are listed as `group/name`, and an unlimited dimension has length `None`, with `numrecs` its current length). A structure's fields come in MATLAB's order, from the attribute `MATLAB_fields`.
- Not supported:
  - HDF5 external and virtual datasets, the shared message heap, filtered fractal heaps, the SZIP, N-bit and scale-offset filters (and the third-party ones such as Blosc and bzip2) and writing; these give an error naming the feature, and datasets over 4 GiB are refused as too large to read into memory;
  - MATLAB v7.3 function handles, objects and tables;
  - complex and elemental Harwell-Boeing matrices;
  - sparse ARFF rows;
  - writing IDL `.sav` files (SciPy cannot either), and IDL system variables.

## In practice

The files were written by SciPy 1.17.1 with `book/generator/data/make_io_refs.py`, read by the library, written again by the library, and read back by SciPy. IDL has no writer, so its row is the other kind of test: the library and `readsav` both read the 47 `.sav` files of SciPy's test suite, and everything they return, flattened into a list of numbers, must agree bit for bit (`book/generator/data/make_idl_refs.py`):

<p class="caption" id="tab-26-12"><strong>Table 26.12.</strong> File exchange with `scipy.io` in both directions.</p>

{{#include ../generated/foundations/io_formats.md}}

Every value survives both directions exactly: floating-point numbers are written in binary, or as text with enough digits to read back the same value. SciPy reads MATLAB logical arrays as `uint8` whether the library or SciPy wrote them. For level 4 the agreement goes further than values: writing back the variables read from SciPy's file gives SciPy's bytes. The IDL test files cover every scalar type, arrays of one to eight dimensions, strings, structures with arrays and nested structures in one and three dimensions, an inherited structure, scalar and array pointers (including null and dangling ones), and a compressed file with several variables.

**Strengths**

- Pure Rust readers and writers, with no HDF5, NetCDF or MATLAB libraries.
- Symmetric Matrix Market and Harwell-Boeing files are expanded on reading, and symmetric matrices can be written in half the space.
- MAT-files of level 4 or 5, in either byte order, compressed or not, with nested cells and structures, and a reader for IDL save files that agrees with SciPy's on all of SciPy's test files.

**Weaknesses**

- Whole files are read into memory; there is no memory mapping or partial reading of large NetCDF variables.
- The HDF5 reader is read-only. It covers the layouts that MATLAB, h5py and netCDF4 write by default, dense links and attributes (2.37), the chunk indexes of layout version 4 (single chunk, implicit, fixed array, version 2 B-tree) and, since 2.47, extensible arrays (the index of datasets that can grow along one dimension, with their paged data blocks, checked on 131 500 one-element chunks and on files with the unlimited dimension first and last) and layout version 5, which HDF5 2.0 writes for chunks over 4 GiB (it is version 4 with wider dimension sizes). Chunks that were never written read as the dataset's fill value. The MATLAB v7.3 mapping was checked on files with MATLAB's layout written by h5py and on two files written by MATLAB itself (from the matio project's test data: nested structures, structure arrays, cells, sparse and character arrays). NOAA's ERSSTv5 NetCDF-4 file (ten million chunked, deflated values) and three NetCDF-3 files from xarray's data repository give the same sums as netCDF4.
- No IDL `.sav` writer, and no IDL files with system variables.
- Level-4 writing is little-endian only, and level-4 reading refuses the VAX and Cray byte orders.

## Exercises

1. How many entries does the `array` format store for a symmetric $n \times n$ matrix, and for a skew-symmetric one?
2. Why can a NetCDF file grow along the unlimited dimension without rewriting the variables already written?
3. A MAT-file element of type `miDOUBLE` holds 12 bytes. How many bytes does it occupy in the file?
4. Why does a Fortran unformatted record carry its length at both ends?
5. A level-4 file starts with the bytes `00 00 03 e8`. In which byte order is it written, and what is its first variable?
6. Why does a `BYTE` array of 5 elements occupy 12 bytes in an IDL save file, and a scalar `INT` four?

<details>
<summary>Hints and answers</summary>

1. $n(n+1)/2$, the lower triangle with the diagonal, and $n(n-1)/2$ for skew-symmetric matrices, whose diagonal is zero.
2. Records are stored after all fixed-size data, and each new record appends one slab of every record variable at the end of the file. Only the record count in the header changes.
3. 8 bytes of tag plus 12 bytes of data padded to 16: 24 bytes.
4. So that a program can `BACKSPACE`: from the trailing marker it can find the start of the record it has just read.
5. Read as a little-endian integer the first four bytes give $\mathtt{e8030000}_{16}$, which is negative ($-402\,456\,576$), so the file is big-endian: $\mathtt{000003e8}_{16} = 1000$. That is $M = 1$ (big-endian), $O = 0$, $P = 0$ (double) and $T = 0$ (a full matrix).
6. Everything in the file is padded to 32 bits. A scalar `INT` sits in the low half of a 32-bit word. A byte array stores its byte count as a 32-bit word and then its bytes, padded to a multiple of four: 4 + 8 = 12.

</details>

## Further reading

- R. F. Boisvert, R. Pozo and K. A. Remington, *The Matrix Market Exchange Formats: Initial Design*, NIST report NISTIR 5935 (1996).
- I. S. Duff, R. G. Grimes and J. G. Lewis, "Sparse matrix test problems", *ACM Transactions on Mathematical Software* 15 (1989) 1–14.
- The MathWorks, *MAT-File Format*, version 7 (2023).
- C. Markwardt, *Unofficial Format Specification of the IDL SAVE File* (cow.physics.wisc.edu/~craigm/idl/savefmt); T. P. Robitaille, `idlsave` (2010), now `scipy.io.readsav`.
- The MathWorks, *MATLAB 4 MAT-file Format* (Application Program Interface Guide, level-4 section).
- R. Rew and G. Davis, "NetCDF: an interface for scientific data access", *IEEE Computer Graphics and Applications* 10 (1990) 76–82; Unidata, *The NetCDF Classic Format Specification*.
- T. A. Davis and Y. Hu, "The University of Florida sparse matrix collection", *ACM Transactions on Mathematical Software* 38 (2011) 1:1–1:25.
