//! MATLAB level-4 `.mat` files (SciPy's `io.loadmat` and `io.savemat` with `format='4'`).
//!
//! A level-4 file has no file header: it is a sequence of variables, each a 20-byte header of five
//! 32-bit integers (`MOPT`, rows, columns, a complex flag and the name length), the NUL-terminated
//! name, and the column-major data (the real part, then the imaginary part when the flag is set).
//! `MOPT = 1000 M + 100 O + 10 P + T` packs the byte order `M` (0 little-endian IEEE, 1
//! big-endian IEEE), a reserved digit `O = 0`, the data type `P` (double, single, int32, int16,
//! uint16 or uint8) and the matrix type `T` (full, text or sparse). A sparse matrix is stored as
//! an `(nnz + 1) × 3` array of 1-based row, column and value, with the matrix dimensions in its
//! last row (a fourth column holds the imaginary parts of a complex one).
//!
//! Variables are returned as [`MatValue`], the same type the level-5 reader produces. Reading
//! accepts both IEEE byte orders; VAX and Cray files are refused. Writing produces little-endian
//! files.
//!
//! See the book entry [Scientific data files](https://jwkunz.github.io/lib_jsl/book/foundations/scientific-files.html#matlab-level-4-files).

use crate::matlab::{MatClass, MatValue};
use lib_jsl_core::ErrorsJSL;
use std::path::Path;

fn bad(msg: &'static str) -> ErrorsJSL {
    ErrorsJSL::InvalidInputRange(msg)
}

/// The version of a MAT-file, as told by its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatVersion {
    /// Level 4: no file header.
    V4,
    /// Level 5 (also the 7.x files that are not HDF5).
    V5,
    /// Version 7.3: an HDF5 file, not supported.
    V73,
}

/// Whether `v` is a valid `MOPT` of a level-4 variable header.
fn valid_mopt(v: i32) -> bool {
    (0..=5000).contains(&v) && (v / 100) % 10 == 0 && (v / 10) % 10 <= 5 && v % 10 <= 2
}

/// Tells the version of a MAT-file (SciPy's `get_matfile_version`): a level-5 file starts with a
/// 128-byte text header ending in a version and an endian indicator; otherwise the first four
/// bytes are tried as the `MOPT` of a level-4 variable in each byte order.
pub fn mat_version(bytes: &[u8]) -> Result<MatVersion, ErrorsJSL> {
    if bytes.len() >= 128 && (&bytes[126..128] == b"IM" || &bytes[126..128] == b"MI") {
        let version = if &bytes[126..128] == b"IM" { u16::from_le_bytes([bytes[124], bytes[125]]) } else { u16::from_be_bytes([bytes[124], bytes[125]]) };
        return match version {
            0x0100 => Ok(MatVersion::V5),
            0x0200 => Ok(MatVersion::V73),
            _ => Err(bad("MAT-file: unknown version")),
        };
    }
    if bytes.len() >= 4 {
        let b = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if valid_mopt(i32::from_le_bytes(b)) || valid_mopt(i32::from_be_bytes(b)) {
            return Ok(MatVersion::V4);
        }
    }
    Err(bad("MAT-file: neither a level-4 nor a level-5 file"))
}

/// The data types of a level-4 variable.
const P_DOUBLE: i32 = 0;
const P_SINGLE: i32 = 1;
const P_INT32: i32 = 2;
const P_INT16: i32 = 3;
const P_UINT16: i32 = 4;
const P_UINT8: i32 = 5;

fn p_size(p: i32) -> usize {
    match p {
        P_DOUBLE => 8,
        P_SINGLE | P_INT32 => 4,
        P_INT16 | P_UINT16 => 2,
        _ => 1,
    }
}

fn p_class(p: i32) -> MatClass {
    match p {
        P_DOUBLE => MatClass::Double,
        P_SINGLE => MatClass::Single,
        P_INT32 => MatClass::Int32,
        P_INT16 => MatClass::Int16,
        P_UINT16 => MatClass::Uint16,
        _ => MatClass::Uint8,
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
    big: bool,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], ErrorsJSL> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("MAT-file (level 4): truncated variable"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn int(&mut self) -> Result<i32, ErrorsJSL> {
        let s: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(if self.big { i32::from_be_bytes(s) } else { i32::from_le_bytes(s) })
    }

    /// `count` values of data type `p`, as `f64`.
    fn values(&mut self, p: i32, count: usize) -> Result<Vec<f64>, ErrorsJSL> {
        let width = p_size(p);
        let bytes = count.checked_mul(width).ok_or_else(|| bad("MAT-file (level 4): dimensions overflow"))?;
        let big = self.big;
        let raw = self.take(bytes)?;
        Ok(raw
            .chunks_exact(width)
            .map(|c| match p {
                P_DOUBLE => {
                    let a: [u8; 8] = c.try_into().expect("8 bytes");
                    if big { f64::from_be_bytes(a) } else { f64::from_le_bytes(a) }
                }
                P_SINGLE => {
                    let a: [u8; 4] = c.try_into().expect("4 bytes");
                    (if big { f32::from_be_bytes(a) } else { f32::from_le_bytes(a) }) as f64
                }
                P_INT32 => {
                    let a: [u8; 4] = c.try_into().expect("4 bytes");
                    (if big { i32::from_be_bytes(a) } else { i32::from_le_bytes(a) }) as f64
                }
                P_INT16 => {
                    let a: [u8; 2] = c.try_into().expect("2 bytes");
                    (if big { i16::from_be_bytes(a) } else { i16::from_le_bytes(a) }) as f64
                }
                P_UINT16 => {
                    let a: [u8; 2] = c.try_into().expect("2 bytes");
                    (if big { u16::from_be_bytes(a) } else { u16::from_le_bytes(a) }) as f64
                }
                _ => c[0] as f64,
            })
            .collect())
    }
}

// ANCHOR: loadmat4
/// Parses a level-4 MAT-file (SciPy's `loadmat`): the variables in file order, as `(name, value)`
/// pairs. Numeric matrices keep their stored type, text becomes a character array, and a sparse
/// matrix a compressed-sparse-column [`MatValue::Sparse`].
pub fn mat4_decode(bytes: &[u8]) -> Result<Vec<(String, MatValue)>, ErrorsJSL> {
    if bytes.len() < 4 {
        return Err(bad("MAT-file (level 4): shorter than one header"));
    }
    let first: [u8; 4] = bytes[..4].try_into().expect("4 bytes");
    let big = if valid_mopt(i32::from_le_bytes(first)) {
        false
    } else if valid_mopt(i32::from_be_bytes(first)) {
        true
    } else {
        return Err(bad("MAT-file (level 4): the first header is not valid in either byte order"));
    };
    let mut c = Cursor { b: bytes, pos: 0, big };
    let mut out = Vec::new();
    while c.pos < bytes.len() {
        let mopt = c.int()?;
        let (rows, cols, imagf, namlen) = (c.int()?, c.int()?, c.int()?, c.int()?);
        if !valid_mopt(mopt) {
            return Err(bad("MAT-file (level 4): invalid MOPT in a variable header"));
        }
        let (m, rest) = (mopt / 1000, mopt % 1000);
        if m > 1 {
            return Err(bad("MAT-file (level 4): VAX and Cray byte orders are not supported"));
        }
        let (p, t) = ((rest / 10) % 10, rest % 10);
        if rows < 0 || cols < 0 || !(0..=1).contains(&imagf) || !(1..=1024).contains(&namlen) {
            return Err(bad("MAT-file (level 4): invalid dimensions or name length"));
        }
        let name_bytes = c.take(namlen as usize)?;
        let name: String = name_bytes.iter().take_while(|&&b| b != 0).map(|&b| b as char).collect();
        let (rows, cols) = (rows as usize, cols as usize);
        let count = rows.checked_mul(cols).ok_or_else(|| bad("MAT-file (level 4): dimensions overflow"))?;
        let real = c.values(p, count)?;
        let imag = if imagf == 1 && t != 2 { Some(c.values(p, count)?) } else { None };
        let value = match t {
            0 => MatValue::Numeric { class: p_class(p), dims: vec![rows, cols], real, imag },
            1 => MatValue::Char { dims: vec![rows, cols], chars: real.iter().map(|&v| char::from_u32(v as u32).unwrap_or('\u{fffd}')).collect() },
            _ => sparse_from_triplets(rows, cols, &real)?,
        };
        out.push((name, value));
    }
    Ok(out)
}
// ANCHOR_END: loadmat4

/// The `(nnz + 1) × 3` (or 4) array of a stored sparse matrix, column-major with `rows` rows, as a
/// compressed-sparse-column matrix.
fn sparse_from_triplets(rows: usize, cols: usize, data: &[f64]) -> Result<MatValue, ErrorsJSL> {
    if rows < 1 || !(cols == 3 || cols == 4) {
        return Err(bad("MAT-file (level 4): a sparse matrix is stored with 3 or 4 columns and at least one row"));
    }
    let nnz = rows - 1;
    let at = |i: usize, j: usize| data[i + j * rows];
    let (nrows, ncols) = (at(nnz, 0), at(nnz, 1));
    if nrows < 0.0 || ncols < 0.0 || nrows.fract() != 0.0 || ncols.fract() != 0.0 || nrows > u32::MAX as f64 || ncols > u32::MAX as f64 {
        return Err(bad("MAT-file (level 4): invalid sparse dimensions"));
    }
    let (nrows, ncols) = (nrows as usize, ncols as usize);
    let mut entries: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(nnz);
    for k in 0..nnz {
        let (i, j) = (at(k, 0), at(k, 1));
        if i < 1.0 || j < 1.0 || i > nrows as f64 || j > ncols as f64 || i.fract() != 0.0 || j.fract() != 0.0 {
            return Err(bad("MAT-file (level 4): a sparse index lies outside the matrix"));
        }
        entries.push((j as usize - 1, i as usize - 1, at(k, 2), if cols == 4 { at(k, 3) } else { 0.0 }));
    }
    entries.sort_by_key(|e| (e.0, e.1));
    let mut col_ptr = vec![0usize; ncols + 1];
    for e in &entries {
        col_ptr[e.0 + 1] += 1;
    }
    for j in 0..ncols {
        col_ptr[j + 1] += col_ptr[j];
    }
    Ok(MatValue::Sparse {
        nrows,
        ncols,
        row_indices: entries.iter().map(|e| e.1).collect(),
        col_ptr,
        real: entries.iter().map(|e| e.2).collect(),
        imag: if cols == 4 { Some(entries.iter().map(|e| e.3).collect()) } else { None },
        logical: false,
    })
}

/// Reads a MAT-file of either level 4 or level 5, by [`mat_version`].
pub fn mat_decode_any(bytes: &[u8]) -> Result<Vec<(String, MatValue)>, ErrorsJSL> {
    match mat_version(bytes)? {
        MatVersion::V4 => mat4_decode(bytes),
        MatVersion::V5 => crate::matlab::mat_decode(bytes),
        MatVersion::V73 => crate::hdf5::mat73_decode(bytes),
    }
}

#[allow(clippy::too_many_arguments)]
fn put_header(out: &mut Vec<u8>, name: &str, p: i32, t: i32, rows: usize, cols: usize, imagf: bool, big: bool) -> Result<(), ErrorsJSL> {
    if name.is_empty() || !name.is_ascii() || name.contains('\0') {
        return Err(bad("MAT-file (level 4): variable names must be non-empty ASCII"));
    }
    if rows > i32::MAX as usize || cols > i32::MAX as usize {
        return Err(bad("MAT-file (level 4): dimension above 2³¹ − 1"));
    }
    let word = |out: &mut Vec<u8>, v: i32| out.extend(if big { v.to_be_bytes() } else { v.to_le_bytes() });
    word(out, i32::from(big) * 1000 + p * 10 + t);
    word(out, rows as i32);
    word(out, cols as i32);
    word(out, imagf as i32);
    word(out, name.len() as i32 + 1);
    out.extend(name.as_bytes());
    out.push(0);
    Ok(())
}

fn put_values(out: &mut Vec<u8>, p: i32, values: &[f64], big: bool) {
    macro_rules! put {
        ($x:expr) => {
            out.extend(if big { $x.to_be_bytes().to_vec() } else { $x.to_le_bytes().to_vec() })
        };
    }
    for &v in values {
        match p {
            P_DOUBLE => put!(v),
            P_SINGLE => put!(v as f32),
            P_INT32 => put!(v as i32),
            P_INT16 => put!(v as i16),
            P_UINT16 => put!(v as u16),
            _ => out.push(v as u8),
        }
    }
}

// ANCHOR: savemat4
/// Writes a level-4 MAT-file (SciPy's `savemat` with `format='4'`), little-endian (see
/// [`mat4_encode_big_endian`] for the other byte order). Level 4 holds
/// two-dimensional arrays of doubles, singles, 32- and 16-bit integers and bytes, text, and sparse
/// matrices: other classes, logical arrays, cells, structures and arrays of more than two
/// dimensions are refused.
pub fn mat4_encode(variables: &[(String, MatValue)]) -> Result<Vec<u8>, ErrorsJSL> {
    mat4_encode_with(variables, false)
}

/// As [`mat4_encode`], big-endian (`MOPT` digit 1): the byte order of MATLAB on 68000 and SPARC
/// machines, read by every level-4 reader.
pub fn mat4_encode_big_endian(variables: &[(String, MatValue)]) -> Result<Vec<u8>, ErrorsJSL> {
    mat4_encode_with(variables, true)
}

fn mat4_encode_with(variables: &[(String, MatValue)], big: bool) -> Result<Vec<u8>, ErrorsJSL> {
    let mut out = Vec::new();
    for (name, v) in variables {
        match v {
            MatValue::Numeric { class, dims, real, imag } => {
                let p = match class {
                    MatClass::Double => P_DOUBLE,
                    MatClass::Single => P_SINGLE,
                    MatClass::Int32 => P_INT32,
                    MatClass::Int16 => P_INT16,
                    MatClass::Uint16 => P_UINT16,
                    MatClass::Uint8 => P_UINT8,
                    _ => return Err(bad("MAT-file (level 4): this numeric class cannot be stored")),
                };
                if dims.len() != 2 || dims[0] * dims[1] != real.len() || imag.as_ref().is_some_and(|i| i.len() != real.len()) {
                    return Err(bad("MAT-file (level 4): arrays must be two-dimensional and match their dimensions"));
                }
                put_header(&mut out, name, p, 0, dims[0], dims[1], imag.is_some(), big)?;
                put_values(&mut out, p, real, big);
                if let Some(im) = imag {
                    put_values(&mut out, p, im, big);
                }
            }
            MatValue::Char { dims, chars } => {
                if dims.len() != 2 || dims[0] * dims[1] != chars.len() || chars.iter().any(|&c| c as u32 > 255) {
                    return Err(bad("MAT-file (level 4): text must be a two-dimensional array of Latin-1 characters"));
                }
                put_header(&mut out, name, P_UINT8, 1, dims[0], dims[1], false, big)?;
                out.extend(chars.iter().map(|&c| c as u32 as u8));
            }
            MatValue::Sparse { nrows, ncols, row_indices, col_ptr, real, imag, logical } => {
                if *logical || col_ptr.len() != ncols + 1 || row_indices.len() != real.len() || imag.as_ref().is_some_and(|i| i.len() != real.len()) {
                    return Err(bad("MAT-file (level 4): invalid or logical sparse matrix"));
                }
                let nnz = real.len();
                let width = if imag.is_some() { 4 } else { 3 };
                let mut ijv = vec![0.0; (nnz + 1) * width];
                let rows = nnz + 1;
                let mut k = 0;
                for j in 0..*ncols {
                    for q in col_ptr[j]..col_ptr[j + 1] {
                        ijv[k] = (row_indices[q] + 1) as f64;
                        ijv[k + rows] = (j + 1) as f64;
                        ijv[k + 2 * rows] = real[q];
                        if let Some(im) = imag {
                            ijv[k + 3 * rows] = im[q];
                        }
                        k += 1;
                    }
                }
                ijv[nnz] = *nrows as f64;
                ijv[nnz + rows] = *ncols as f64;
                put_header(&mut out, name, P_DOUBLE, 2, rows, width, false, big)?;
                put_values(&mut out, P_DOUBLE, &ijv, big);
            }
            _ => return Err(bad("MAT-file (level 4): logical arrays, cells and structures cannot be stored")),
        }
    }
    Ok(out)
}
// ANCHOR_END: savemat4

/// Reads a level-4 MAT-file.
pub fn read_mat4_file(path: impl AsRef<Path>) -> Result<Vec<(String, MatValue)>, ErrorsJSL> {
    mat4_decode(&std::fs::read(path).map_err(|_| ErrorsJSL::RuntimeError("could not read the MAT-file"))?)
}

/// Writes a level-4 MAT-file.
pub fn write_mat4_file(path: impl AsRef<Path>, variables: &[(String, MatValue)]) -> Result<(), ErrorsJSL> {
    std::fs::write(path, mat4_encode(variables)?).map_err(|_| ErrorsJSL::RuntimeError("could not write the MAT-file"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<(String, MatValue)> {
        vec![
            ("a".into(), MatValue::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.5]])),
            ("z".into(), MatValue::Numeric { class: MatClass::Double, dims: vec![1, 2], real: vec![1.0, -2.0], imag: Some(vec![0.5, 3.0]) }),
            ("i16".into(), MatValue::Numeric { class: MatClass::Int16, dims: vec![2, 1], real: vec![-7.0, 300.0], imag: None }),
            ("u8".into(), MatValue::Numeric { class: MatClass::Uint8, dims: vec![1, 3], real: vec![0.0, 128.0, 255.0], imag: None }),
            ("f32".into(), MatValue::Numeric { class: MatClass::Single, dims: vec![1, 2], real: vec![0.5, -1.25], imag: None }),
            ("s".into(), MatValue::from_text("héllo")),
            ("sp".into(), MatValue::Sparse { nrows: 3, ncols: 2, row_indices: vec![0, 2, 1], col_ptr: vec![0, 2, 3], real: vec![1.0, 2.0, 3.0], imag: None, logical: false }),
            ("spz".into(), MatValue::Sparse { nrows: 2, ncols: 2, row_indices: vec![1, 0], col_ptr: vec![0, 1, 2], real: vec![1.0, 2.0], imag: Some(vec![-1.0, 0.5]), logical: false }),
            ("e".into(), MatValue::Numeric { class: MatClass::Double, dims: vec![0, 0], real: vec![], imag: None }),
        ]
    }

    #[test]
    fn big_endian_writing_round_trips() {
        let vars = vec![
            ("a".to_string(), MatValue::from_rows(&[vec![1.0, 2.5], vec![-3.0, 4.0]])),
            ("n".to_string(), MatValue::Numeric { class: MatClass::Int16, dims: vec![1, 3], real: vec![1.0, -2.0, 300.0], imag: None }),
            ("z".to_string(), MatValue::Numeric { class: MatClass::Double, dims: vec![1, 2], real: vec![1.0, 2.0], imag: Some(vec![-1.0, 0.5]) }),
            ("t".to_string(), MatValue::from_text("hi")),
        ];
        let big = mat4_encode_big_endian(&vars).unwrap();
        let little = mat4_encode(&vars).unwrap();
        assert_eq!(big.len(), little.len());
        assert_eq!(&big[..4], &1000i32.to_be_bytes());
        assert_eq!(mat4_decode(&big).unwrap(), mat4_decode(&little).unwrap());
        assert_eq!(mat_version(&big).unwrap(), MatVersion::V4);
    }

    #[test]
    fn round_trip() {
        let vars = sample();
        let bytes = mat4_encode(&vars).unwrap();
        assert_eq!(mat_version(&bytes).unwrap(), MatVersion::V4);
        assert_eq!(mat4_decode(&bytes).unwrap(), vars);
        assert_eq!(mat_decode_any(&bytes).unwrap(), vars);
    }

    #[test]
    fn reads_big_endian() {
        // `x = [1 2]` as a big-endian double matrix: MOPT = 1000.
        let mut b = Vec::new();
        for v in [1000i32, 1, 2, 0, 2] {
            b.extend(v.to_be_bytes());
        }
        b.extend(b"x\0");
        for v in [1.0f64, 2.0] {
            b.extend(v.to_be_bytes());
        }
        assert_eq!(mat_version(&b).unwrap(), MatVersion::V4);
        assert_eq!(mat4_decode(&b).unwrap(), vec![("x".to_string(), MatValue::from_slice(&[1.0, 2.0]))]);
    }

    #[test]
    fn version_detection_and_refusals() {
        let v5 = crate::matlab::mat_encode(&sample()[..1], false).unwrap();
        assert_eq!(mat_version(&v5).unwrap(), MatVersion::V5);
        assert!(mat_decode_any(&v5).is_ok());
        assert!(mat_version(&[0xff; 8]).is_err());
        assert!(mat4_encode(&[("l".into(), MatValue::Logical { dims: vec![1, 1], data: vec![true] })]).is_err());
        assert!(mat4_encode(&[("n".into(), MatValue::Numeric { class: MatClass::Int64, dims: vec![1, 1], real: vec![1.0], imag: None })]).is_err());
        assert!(mat4_encode(&[("t".into(), MatValue::Numeric { class: MatClass::Double, dims: vec![1, 1, 2], real: vec![1.0, 2.0], imag: None })]).is_err());
        assert!(mat4_encode(&[("".into(), MatValue::from_slice(&[1.0]))]).is_err());
    }

    #[test]
    fn truncated_and_corrupt_files_are_errors() {
        let bytes = mat4_encode(&sample()).unwrap();
        for cut in [3usize, 10, 19, 25, bytes.len() - 1] {
            assert!(mat4_decode(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        // A sparse matrix whose row index lies beyond its dimensions: [[99, 1, 5], [3, 2, 0]].
        let mut bad_sparse = Vec::new();
        for v in [2i32, 2, 3, 0, 3] {
            bad_sparse.extend(v.to_le_bytes());
        }
        bad_sparse.extend(b"s\0");
        for v in [99.0f64, 3.0, 1.0, 2.0, 5.0, 0.0] {
            bad_sparse.extend(v.to_le_bytes());
        }
        assert!(mat4_decode(&bad_sparse).is_err());
        // Random bytes never panic.
        let mut state = 99u64;
        for _ in 0..200 {
            let junk: Vec<u8> = (0..64).map(|_| { state = state.wrapping_mul(6364136223846793005).wrapping_add(1); (state >> 56) as u8 }).collect();
            let _ = mat4_decode(&junk);
        }
    }
}
