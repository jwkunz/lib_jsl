# Data files: CSV and NumPy .npy and .npz

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Exchange tables and arrays with spreadsheets, databases and Python: delimited text that any program can read, and a binary array format that keeps types and shapes exactly, and the ZIP archive of such arrays that NumPy calls `.npz` |
| **Devised by** | Delimited text since the 1970s, standardised by Yakov Shafranovich in RFC 4180 (2005); Robert Kern and the NumPy developers (2007), the `.npy` format and `.npz` archives; Phil Katz (1989), the ZIP format, whose ZIP64 extension (2001) lifted the 4 GiB limits |
| **Accuracy** | Python's `csv` module and NumPy read the library's files identically, and the library reads every tested `.npy` dtype, byte order, memory order and format version, and every member of five `.npz` archives, identically (tables below) |
| **Cost** | $O(\text{size})$ |
| **Read first** | Nothing beyond the [Preliminaries](../preliminaries.md) |
| **API** | [`parse_csv`](../../api/lib_jsl_file_io/csv/fn.parse_csv.html), [`format_csv`](../../api/lib_jsl_file_io/csv/fn.format_csv.html), [`format_csv_f64`](../../api/lib_jsl_file_io/csv/fn.format_csv_f64.html), [`read_csv_file`](../../api/lib_jsl_file_io/csv/fn.read_csv_file.html), [`write_csv_file`](../../api/lib_jsl_file_io/csv/fn.write_csv_file.html), [`CsvTable`](../../api/lib_jsl_file_io/csv/struct.CsvTable.html) (`column_index`, `column_f64`, `to_f64_rows`), [`npy_decode`](../../api/lib_jsl_file_io/npy/fn.npy_decode.html), [`npy_encode`](../../api/lib_jsl_file_io/npy/fn.npy_encode.html), [`read_npy_file`](../../api/lib_jsl_file_io/npy/fn.read_npy_file.html), [`write_npy_file`](../../api/lib_jsl_file_io/npy/fn.write_npy_file.html), [`NpyArray`](../../api/lib_jsl_file_io/npy/struct.NpyArray.html) (`to_f64`, `from_f64`), [`NpyData`](../../api/lib_jsl_file_io/npy/enum.NpyData.html), [`npz_decode`](../../api/lib_jsl_file_io/npz/fn.npz_decode.html), [`npz_encode`](../../api/lib_jsl_file_io/npz/fn.npz_encode.html), [`npz_encode_positional`](../../api/lib_jsl_file_io/npz/fn.npz_encode_positional.html), [`NpzArchive`](../../api/lib_jsl_file_io/npz/struct.NpzArchive.html) (`names`, `get`, `raw`), [`read_npz_file`](../../api/lib_jsl_file_io/npz/fn.read_npz_file.html), [`write_npz_file`](../../api/lib_jsl_file_io/npz/fn.write_npz_file.html) |

</div>

## Overview

Scientific work moves data between programs constantly. **CSV** (comma-separated values) is the universal table format. Every spreadsheet, database and plotting tool reads it, and a person can read it too. Its weaknesses are that numbers become text and that fields containing commas, quotes or line breaks must be quoted. **`.npy`** is NumPy's binary format for one array: a small text header giving the element type, the memory order and the shape, then the raw bytes. It round-trips floats exactly, loads fast, and is the easiest way to hand arrays to and from Python. **`.npz`** holds several arrays by name: a ZIP archive with one `.npy` member per array, stored (`numpy.savez`) or deflated (`numpy.savez_compressed`).

## Where it is used

CSV and NumPy files are how numerical results leave a program.

- **Spreadsheets and databases.** CSV is the lingua franca for tables of measurements, experiment logs and results sent to colleagues.
- **Python workflows.** `.npy` and `.npz` files exchange arrays with NumPy, SciPy and machine-learning tools without conversion errors.
- **Reproducibility.** Saving inputs and outputs of a computation in a standard format lets others rerun and check it.

## History

Comma-separated lists of values appear in IBM's FORTRAN list-directed input of 1972, and the format spread with spreadsheets from VisiCalc (1979) onwards. It went unstandardised for decades, which is why programs still disagree on quoting, delimiters and line endings. Yakov Shafranovich's RFC 4180 (2005) wrote down the common rules: fields separated by commas, records by line breaks, and fields with special characters wrapped in double quotes, with embedded quotes doubled. NumPy's `.npy` format was proposed by Robert Kern in NEP 1 (2007) as a simple, documented replacement for pickling arrays. Version 2.0 (2014) allowed larger headers, and version 3.0 (2018) UTF-8 field names in structured types. `numpy.savez` followed in the same period, built on Python's `zipfile`. The ZIP container itself is Phil Katz's (PKZIP, 1989); the 2001 ZIP64 extension added 64-bit sizes and offsets, which NumPy asks for on every member, since it cannot know in advance how large an array will be.

## The idea

### CSV

The parser reads characters into fields, with a flag for whether it is inside quotes. Outside quotes, the delimiter ends a field and a line break (LF or CRLF) ends a record. Inside quotes, everything is literal except a doubled quote, which stands for one quote character, and a single quote, which closes the field. A quote in the middle of an unquoted field, or a quoted field never closed, is an error rather than a guess. The writer quotes exactly the fields that need it:

```rust,ignore
{{#include ../../../crates/file_io/src/csv.rs:write_field}}
```

For numbers, `format_csv_f64` writes Rust's shortest representation that parses back to the same `f64`, so numeric tables round-trip exactly, and writes `NaN` as an empty field. `column_f64` and `to_f64_rows` read empty fields back as `NaN`. A blank line is therefore a record with one empty field, not nothing, unlike Python's `csv` module, so that one-column tables with missing values survive a round trip.

### NumPy .npy

The file starts with the magic string `\x93NUMPY`, a major and minor version, and a little-endian header length: two bytes in version 1.0, four in 2.0 and 3.0. The header is a Python dictionary literal such as `{'descr': '<f8', 'fortran_order': False, 'shape': (3, 4), }`, padded with spaces so the data start on a 64-byte boundary. The `descr` code gives the byte order (`<` little, `>` big, `|` not applicable), the kind (`b` boolean, `i` signed, `u` unsigned, `f` float, `c` complex) and the size in bytes.

```rust,ignore
{{#include ../../../crates/file_io/src/npy.rs:npy_decode}}
```

The reader handles booleans, signed and unsigned integers of 1 to 8 bytes, 16-, 32- and 64-bit floats (half precision is widened to single, exactly, and written back as single) and 64- and 128-bit complex numbers, in either byte order and in C or Fortran order, and returns elements in C (row-major) order as an [`NpyData`](../../api/lib_jsl_file_io/npy/enum.NpyData.html) variant of the right type. `to_f64` converts any real type to an `ndarray` of `f64`. The writer produces version 1.0, little-endian and C order, which every NumPy reads.

### NumPy .npz

An archive is a sequence of members, each a local header, the (possibly deflated) data and, optionally, a data descriptor, followed by a **central directory** that lists every member again, and an **end-of-central-directory record** that locates the directory. Because the directory is at the end, a reader starts there: it searches backwards for the end record's signature, reads the directory, and then jumps to each member.

- The central directory is the authority. A member's local header can carry zeros for the sizes and the checksum when the writer could not seek back, and a data descriptor after the data then supplies them. Reading from the directory means those files need no special case.
- When a size or an offset reaches $2^{32} - 1$, or there are 65 535 members or more, the fixed fields hold the marker `0xFFFFFFFF` and a *ZIP64 extra field* holds the 64-bit value; the end record is preceded by a ZIP64 end record and a locator.
- Each member is a CRC-32 checked, stored or deflated `.npy` file called `<name>.npy`. `numpy.load` shows the names without the suffix, and `savez` names positional arrays `arr_0`, `arr_1`, and so on.

An archive is also a way to attack the program that reads it, so the reader refuses what it cannot handle safely: encrypted members, compression methods other than stored and deflate, names that are absolute or contain `..`, a backslash or a drive letter, two members of one name, a directory that does not fit in the file, a member whose expanded size differs from the one recorded, one that expands past 64 GiB (or past the size the directory declares, which stops a decompression bomb early) and a CRC-32 mismatch. Nothing is extracted by name.

### Reading and writing other programs' files

Files written by Python's libraries, read by this one:

<p class="caption" id="tab-26-9"><strong>Table 26.9.</strong> CSV and NumPy files written by Python and read by the library.</p>

{{#include ../generated/foundations/reading_data.md}}

Files written by this library, read by Python's:

<p class="caption" id="tab-26-10"><strong>Table 26.10.</strong> CSV and NumPy files written by the library and read by Python.</p>

{{#include ../generated/foundations/interop_data.md}}

Archives:

<p class="caption" id="tab-26-11"><strong>Table 26.11.</strong> `.npz` archives written by NumPy and Python and read by the library, and written by the library and read by NumPy.</p>

{{#include ../generated/foundations/npz_archives.md}}

## Algorithm

**Parsing CSV.** The parser reads one character at a time and is in one of two states.

- *Outside quotes*: a delimiter ends the current field; a line ending ends the current field
  and the record; a quote at the start of a field enters the quoted state; any other
  character is added to the field.
- *Inside quotes*: two quotes in a row add one quote to the field; a single quote leaves the
  quoted state; any other character, including a delimiter or a line ending, is added to the
  field.

When reading a file, a byte-order mark at the very start is removed first.

**Writing CSV**: for each field, if it contains the delimiter, a quote, a carriage return or a
line feed, write it between quotes with every quote inside it doubled; otherwise write it as
it is.

**Reading an `.npy` file.**

1. Check the six-byte magic string and read the version.
2. Read the length of the header: two bytes in version 1, four in later versions.
3. Parse the header, a Python dictionary written as text, for the three keys `descr` (the
   element type and byte order), `fortran_order` and `shape`.
4. Check that the amount of data that follows equals the product of the shape times the
   element size.
5. Read the elements, swapping bytes if the file's byte order differs from the machine's.
6. If the file is in Fortran (column-major) order, transpose to C (row-major) order.

**Reading an `.npz` archive.**

1. Search backwards, from the last byte, for the end-of-central-directory signature whose comment length reaches exactly the end of the file.
2. If a field is `0xFFFF` or `0xFFFFFFFF`, follow the locator just before it to the ZIP64 end record and take the member count, directory size and offset from there.
3. For each directory entry read the name, method, CRC-32, compressed and expanded sizes and offset, replacing a size or offset equal to `0xFFFFFFFF` by the value in the ZIP64 extra field, in the order expanded size, compressed size, offset. Refuse unsafe names and repeated names.
4. To read a member, check its local header's signature, skip it (its name and extra field lengths are its own), take the compressed bytes, expand them to at most the recorded size, and check the size and the CRC-32.
5. Decode the result as `.npy`.

**Writing an `.npz` archive**: encode each array as `.npy`; store it, or deflate it; write a local header (with ZIP64 sizes only if needed), the name and the data; then the central directory with the same information, and the end record, preceded by the ZIP64 end record and locator if a count, size or offset needs them.

**Writing an `.npy` file**: build the header dictionary; pad it with spaces and a final
newline so that the data begins at a multiple of 64 bytes; write the magic string, version,
header length and header; append the elements in little-endian order.

## Implementation

- `CsvTable` holds an optional header and rows of `String` fields; rows may have different lengths, and `to_f64_rows` checks them.
- `NpyArray::new` checks that the shape matches the data length; an empty shape is a scalar.

```rust,ignore
{{#include ../../../crates/file_io/src/npz.rs:zip_read}}
```

```rust,ignore
{{#include ../../../crates/file_io/src/npz.rs:savez}}
```

- `NpzArchive` borrows the bytes and decodes members on demand, as `numpy.load` does: `names`, `contains`, `raw` (a member's bytes, checked) and `get` (a member as `NpyArray`). `npz_decode` reads all the `.npy` members at once.
- `npz_encode` takes names and arrays; names must be distinct and free of `/`, `\`, `..` and a trailing `.npy`, so that every archive it writes is one the reader accepts. `npz_encode_positional` names arrays `arr_0`, `arr_1`, ... Writing deflates with level 6 when `compressed`, and falls back to stored blocks for data that do not compress.
- `npz_encode_zip64` writes the ZIP64 records on every member and on the directory, as a test of readers: a file of that kind is what an archive with a member beyond 4 GiB looks like. The sizes are 64-bit throughout, but memory, not the format, limits the arrays: a member is built in memory.

## In practice

```rust,ignore
{{#include ../../../crates/file_io/examples/file_io_data.rs}}
```

```text
header Some(["city", "population", "note"])
  ["Paris", "2102650", "capital, France"]
  ["Saint-Étienne", "172718", "say \"Sainté\""]
total population 2275368
written back:
city;population;note
Paris;2102650;capital, France
Saint-Étienne;172718;"say ""Sainté"""
numbers (NaN as an empty field):
x,y
0.1,1e-300
,-2.5
.npy: 176 bytes, header "{'descr': '<f8', 'fortran_order': False, 'shape':"
shape [2, 3], identical: true
uint16 array as f64: [1.0, 2.0, 3.0, 4.0]
```

Writing back with semicolons quotes only the field containing quotes. Its comma no longer needs protecting.

**Strengths**

- RFC 4180 CSV with any delimiter, exact numeric round trips, and strict errors on malformed quoting.
- `.npy` reading for the common numeric dtypes in any byte order, memory order and format version, checked against NumPy.

**Weaknesses**

- No type inference, comment lines or dialect detection for CSV, and the whole file is read into memory.
- No structured (record) dtypes, strings or memory mapping. Half-precision arrays are widened to single on reading, so they are written back as single.
- Archives are read and written in memory, whole; members are decoded one at a time, but a member's bytes are all expanded together. ZIP archives of several volumes, encrypted members, and compression methods other than stored and deflate are refused.

## Exercises

1. Write the CSV state machine as a table of (state, character) transitions, and check how it handles `"a""b",c`.
2. Show that writing $x$ with the shortest round-trip representation and parsing it back gives exactly $x$.
3. Work out the header padding of a version 1.0 `.npy` file for a `(3, 4)` float64 array.
4. Convert a Fortran-order index $(i, j, k)$ of an array of shape $(a, b, c)$ to its C-order position.
5. Why does NumPy put the data on a 64-byte boundary?
6. Why does a ZIP reader start at the end of the file, and why does it read sizes from the central directory instead of the local headers?
7. A deflated ZIP member declares an expanded size of 100 bytes, and its data expand to a gigabyte. How does the reader stop this, and why before the CRC check?

<details>
<summary>Hints and answers</summary>

1. The states are: field start, in unquoted field, in quoted field, quote seen inside a quoted field. In `"a""b",c` the first quote opens a quoted field, the doubled quote yields a literal `"`, the next quote closes the field, and the comma ends it, giving fields `a"b` and `c`.
2. The shortest round-trip representation is the shortest decimal string that parses back to the same double; by definition parsing it recovers $x$ exactly.
3. The header string for shape `(3, 4)` is `{'descr': '<f8', 'fortran_order': False, 'shape': (3, 4), }`, 59 characters. The preamble is 10 bytes, plus the newline: 70 bytes, padded with spaces to 128, so the header length field is 118.
4. In Fortran order the element $(i, j, k)$ is at offset $i + a(j + bk)$; in C order it is at $(ib + j)c + k$.
5. A 64-byte boundary matches the cache-line size and the width of AVX-512 vectors, so the array data can be memory-mapped and used with aligned loads.
6. The end record is the only part of the file whose position is known from the end, and it points at the directory, which points at every member: the writer need not know sizes in advance, and can append members and then the directory. The local header of a member written to a stream that cannot seek holds zeros for the sizes and CRC, because they were not known when it was written; the true values follow the data in a descriptor, and are repeated in the directory.
7. Inflation is given the declared size as its limit and fails as soon as the output would exceed it, so memory use is bounded by what the (untrusted) directory declares, and that is itself bounded at 64 GiB. The CRC can only be computed on a complete output, which is what must not be allowed to grow without limit.

</details>

## Further reading

- Y. Shafranovich, "Common format and MIME type for comma-separated values (CSV) files", RFC 4180, 2005.
- R. Kern, "A simple file format for NumPy arrays", NumPy Enhancement Proposal 1, 2007.
- PKWARE Inc., *ZIP File Format Specification* (APPNOTE.TXT), version 6.3.10 (2022): the end-of-central-directory record, central directory and ZIP64 extensions.
- NumPy documentation, `numpy.savez`, `numpy.savez_compressed` and `numpy.load`.
- C. R. Harris et al., "Array programming with NumPy", *Nature* 585 (2020) 357–362.
