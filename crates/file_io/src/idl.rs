//! IDL `.sav` files (SciPy's `io.readsav`): the SAVE format of Harris Geospatial's Interactive Data
//! Language, as documented by Craig Markwardt's *Unofficial Format Specification*.
//!
//! A file is `SR` and a format code (`\0\x04`, or `\0\x06` when every record is zlib-compressed),
//! then records. Each has a type, the absolute offset of the next record (64 bits), four unused
//! bytes and a body. All values are big-endian and padded to 32-bit boundaries: bytes and 16-bit
//! integers take four bytes as scalars, a byte array is padded to a multiple of four, strings
//! carry their length. A `VARIABLE` record holds a name, a type descriptor (a type code, flags,
//! and for arrays and structures their descriptors) and the data; pointers refer to `HEAP_DATA`
//! records by index, and are replaced by the values they point to.
//!
//! Reading covers every scalar type, arrays of up to eight dimensions, strings, structures
//! (nested, in arrays, inherited), pointers and object references, and compressed files.
//! There is no writer; SciPy has none either.
//!
//! See the book entry [Scientific data files](https://jwkunz.github.io/lib_jsl/book/foundations/scientific-files.html#idl-save-files).

use crate::deflate::zlib_decompress;
use lib_jsl_core::ErrorsJSL;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

fn bad(msg: &'static str) -> ErrorsJSL {
    ErrorsJSL::InvalidInputRange(msg)
}

/// The type of a numeric IDL value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IdlType {
    /// `BYTE`, 8-bit unsigned.
    Byte,
    /// `INT`, 16-bit signed.
    Int,
    /// `LONG`, 32-bit signed.
    Long,
    /// `FLOAT`, 32-bit.
    Float,
    /// `DOUBLE`, 64-bit.
    Double,
    /// `COMPLEX`, two 32-bit floats.
    Complex,
    /// `DCOMPLEX`, two 64-bit floats.
    DComplex,
    /// `UINT`, 16-bit unsigned.
    UInt,
    /// `ULONG`, 32-bit unsigned.
    ULong,
    /// `LONG64`, 64-bit signed.
    Long64,
    /// `ULONG64`, 64-bit unsigned.
    ULong64,
}

/// A value read from a save file. Arrays have NumPy's shape, which is IDL's dimensions reversed:
/// IDL's `a[i, j]` is element `[j][i]`. Data are in the file's order, which is row-major in that
/// shape. A scalar has empty `dims`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum IdlValue {
    /// A null pointer, or a pointer whose target is not in the file.
    Null,
    /// Numbers, converted to `f64` (64-bit integers beyond 2⁵³ lose precision); complex values
    /// have an imaginary part.
    Number { kind: IdlType, dims: Vec<usize>, real: Vec<f64>, imag: Option<Vec<f64>> },
    /// Strings, in Latin-1.
    Str { dims: Vec<usize>, data: Vec<String> },
    /// A structure array: the structure's name, the field names, and for each element one value
    /// per field.
    Struct { name: String, dims: Vec<usize>, fields: Vec<String>, elements: Vec<Vec<IdlValue>> },
    /// An array of pointers or object references, each replaced by its target.
    Objects { dims: Vec<usize>, items: Vec<IdlValue> },
    /// A pointer, before it is replaced by its target. Never returned by [`idl_decode`].
    Pointer(i32),
}

/// The descriptive records of a save file, where present.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct IdlInfo {
    /// When the file was written.
    pub date: Option<String>,
    pub user: Option<String>,
    pub host: Option<String>,
    /// The save-file format version.
    pub format: Option<i32>,
    /// The writer's architecture, operating system and IDL release.
    pub arch: Option<String>,
    pub os: Option<String>,
    pub release: Option<String>,
    pub notice: Option<String>,
    pub description: Option<String>,
    pub author: Option<String>,
    pub title: Option<String>,
    pub idcode: Option<String>,
}

/// A parsed save file.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct IdlSave {
    /// The variables in file order, with their names as saved (IDL names are case-insensitive).
    pub variables: Vec<(String, IdlValue)>,
    pub info: IdlInfo,
}

impl IdlSave {
    /// A variable by name, ignoring case as IDL does.
    pub fn get(&self, name: &str) -> Option<&IdlValue> {
        self.variables.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v)
    }
}

#[derive(Clone, Debug)]
struct ArrayDesc {
    nelements: usize,
    ndims: usize,
    dims: Vec<usize>,
}

impl ArrayDesc {
    /// NumPy's shape: IDL's dimensions reversed, or just the length for a vector.
    fn shape(&self) -> Result<Vec<usize>, ErrorsJSL> {
        if self.ndims <= 1 {
            return Ok(vec![self.nelements]);
        }
        let mut d: Vec<usize> = self.dims[..self.ndims].to_vec();
        d.reverse();
        if d.iter().try_fold(1usize, |a, &b| a.checked_mul(b)) != Some(self.nelements) {
            return Err(bad("IDL save file: array dimensions do not match the number of elements"));
        }
        Ok(d)
    }
}

#[derive(Debug)]
struct Tag {
    name: String,
    typecode: i32,
    array: bool,
    structure: bool,
    arr: Option<ArrayDesc>,
    sub: Option<Rc<StructDesc>>,
}

#[derive(Debug)]
struct StructDesc {
    name: String,
    tags: Vec<Tag>,
}

#[derive(Debug)]
struct TypeDesc {
    typecode: i32,
    array: Option<ArrayDesc>,
    structure: Option<(ArrayDesc, Rc<StructDesc>)>,
}

/// A big-endian reader over one record's body.
struct Rd<'a> {
    b: &'a [u8],
    pos: usize,
    defs: &'a mut HashMap<String, Rc<StructDesc>>,
}

const MAX_DEPTH: usize = 64;

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], ErrorsJSL> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("IDL save file: truncated record"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), ErrorsJSL> {
        self.take(n).map(|_| ())
    }

    fn long(&mut self) -> Result<i32, ErrorsJSL> {
        Ok(i32::from_be_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, ErrorsJSL> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn align(&mut self) {
        if !self.pos.is_multiple_of(4) {
            self.pos = (self.pos + 4 - self.pos % 4).min(self.b.len());
        }
    }

    fn count(&mut self) -> Result<usize, ErrorsJSL> {
        usize::try_from(self.long()?).map_err(|_| bad("IDL save file: negative count"))
    }

    /// A string: its length, the bytes, padded to 32 bits.
    fn string(&mut self) -> Result<String, ErrorsJSL> {
        let n = self.long()?;
        if n <= 0 {
            return Ok(String::new());
        }
        let s: String = self.take(n as usize)?.iter().map(|&c| c as char).collect();
        self.align();
        Ok(s)
    }

    /// A data string, whose length is given twice.
    fn string_data(&mut self) -> Result<String, ErrorsJSL> {
        let n = self.long()?;
        if n <= 0 {
            return Ok(String::new());
        }
        let m = self.count()?;
        let s: String = self.take(m)?.iter().map(|&c| c as char).collect();
        self.align();
        Ok(s)
    }

    fn array_desc(&mut self) -> Result<ArrayDesc, ErrorsJSL> {
        let start = self.long()?;
        match start {
            8 => {
                self.skip(4)?;
                let _nbytes = self.long()?;
                let nelements = self.count()?;
                let ndims = self.count()?;
                self.skip(8)?;
                let nmax = self.count()?;
                if ndims > nmax || nmax > 64 {
                    return Err(bad("IDL save file: invalid array descriptor"));
                }
                let dims = (0..nmax).map(|_| self.count()).collect::<Result<Vec<_>, _>>()?;
                Ok(ArrayDesc { nelements, ndims, dims })
            }
            18 => {
                self.skip(8)?;
                let _nbytes = self.u64()?;
                let nelements = usize::try_from(self.u64()?).map_err(|_| bad("IDL save file: array too large"))?;
                let ndims = self.count()?;
                self.skip(8)?;
                if ndims > 8 {
                    return Err(bad("IDL save file: invalid array descriptor"));
                }
                let mut dims = Vec::new();
                for _ in 0..8 {
                    if self.long()? != 0 {
                        return Err(bad("IDL save file: expected a zero in a 64-bit array descriptor"));
                    }
                    dims.push(self.count()?);
                }
                Ok(ArrayDesc { nelements, ndims, dims })
            }
            _ => Err(bad("IDL save file: unknown array descriptor")),
        }
    }

    fn struct_desc(&mut self, depth: usize) -> Result<Rc<StructDesc>, ErrorsJSL> {
        if depth > MAX_DEPTH {
            return Err(bad("IDL save file: structure nesting too deep"));
        }
        if self.long()? != 9 {
            return Err(bad("IDL save file: expected a structure descriptor"));
        }
        let name = self.string()?;
        let predef = self.long()?;
        let ntags = self.count()?;
        let _nbytes = self.long()?;
        let (predefined, inherits, is_super) = (predef & 1 != 0, predef & 2 != 0, predef & 4 != 0);
        if predefined {
            return self.defs.get(&name).cloned().ok_or_else(|| bad("IDL save file: a predefined structure is not defined earlier"));
        }
        if ntags > self.b.len() {
            return Err(bad("IDL save file: invalid structure descriptor"));
        }
        let mut tags = Vec::with_capacity(ntags);
        for _ in 0..ntags {
            let mut offset = self.long()?;
            if offset == -1 {
                offset = 0;
                self.skip(8)?;
            }
            let _ = offset;
            let typecode = self.long()?;
            let flags = self.long()?;
            tags.push(Tag { name: String::new(), typecode, array: flags & 4 != 0, structure: flags & 32 != 0, arr: None, sub: None });
        }
        for t in tags.iter_mut() {
            t.name = self.string()?;
        }
        for t in tags.iter_mut().filter(|t| t.array) {
            t.arr = Some(self.array_desc()?);
        }
        for t in tags.iter_mut().filter(|t| t.structure) {
            t.sub = Some(self.struct_desc(depth + 1)?);
        }
        if inherits || is_super {
            let _classname = self.string()?;
            let nsup = self.count()?;
            if nsup > self.b.len() {
                return Err(bad("IDL save file: invalid superclass count"));
            }
            for _ in 0..nsup {
                self.string()?;
            }
            for _ in 0..nsup {
                self.struct_desc(depth + 1)?;
            }
        }
        let desc = Rc::new(StructDesc { name: name.clone(), tags });
        self.defs.insert(name, desc.clone());
        Ok(desc)
    }

    fn type_desc(&mut self) -> Result<TypeDesc, ErrorsJSL> {
        let typecode = self.long()?;
        let flags = self.long()?;
        if flags & 2 != 0 {
            return Err(bad("IDL save file: system variables are not supported"));
        }
        let (array, structure) = (flags & 4 != 0, flags & 32 != 0);
        if structure {
            let a = self.array_desc()?;
            let s = self.struct_desc(0)?;
            Ok(TypeDesc { typecode, array: None, structure: Some((a, s)) })
        } else if array {
            Ok(TypeDesc { typecode, array: Some(self.array_desc()?), structure: None })
        } else {
            Ok(TypeDesc { typecode, array: None, structure: None })
        }
    }

    /// A scalar of type `code`.
    fn data(&mut self, code: i32) -> Result<IdlValue, ErrorsJSL> {
        let num = |kind, v: f64| IdlValue::Number { kind, dims: Vec::new(), real: vec![v], imag: None };
        Ok(match code {
            1 => {
                if self.long()? != 1 {
                    return Err(bad("IDL save file: error reading a byte variable"));
                }
                let v = self.take(4)?[0];
                num(IdlType::Byte, v as f64)
            }
            2 => num(IdlType::Int, i16::from_be_bytes(self.take(4)?[2..4].try_into().expect("2 bytes")) as f64),
            3 => num(IdlType::Long, self.long()? as f64),
            4 => num(IdlType::Float, f32::from_be_bytes(self.take(4)?.try_into().expect("4 bytes")) as f64),
            5 => num(IdlType::Double, f64::from_be_bytes(self.take(8)?.try_into().expect("8 bytes"))),
            6 => {
                let re = f32::from_be_bytes(self.take(4)?.try_into().expect("4 bytes")) as f64;
                let im = f32::from_be_bytes(self.take(4)?.try_into().expect("4 bytes")) as f64;
                IdlValue::Number { kind: IdlType::Complex, dims: Vec::new(), real: vec![re], imag: Some(vec![im]) }
            }
            7 => IdlValue::Str { dims: Vec::new(), data: vec![self.string_data()?] },
            9 => {
                let re = f64::from_be_bytes(self.take(8)?.try_into().expect("8 bytes"));
                let im = f64::from_be_bytes(self.take(8)?.try_into().expect("8 bytes"));
                IdlValue::Number { kind: IdlType::DComplex, dims: Vec::new(), real: vec![re], imag: Some(vec![im]) }
            }
            10 | 11 => IdlValue::Pointer(self.long()?),
            12 => num(IdlType::UInt, u16::from_be_bytes(self.take(4)?[2..4].try_into().expect("2 bytes")) as f64),
            13 => num(IdlType::ULong, u32::from_be_bytes(self.take(4)?.try_into().expect("4 bytes")) as f64),
            14 => num(IdlType::Long64, i64::from_be_bytes(self.take(8)?.try_into().expect("8 bytes")) as f64),
            15 => num(IdlType::ULong64, self.u64()? as f64),
            _ => return Err(bad("IDL save file: unknown variable type")),
        })
    }

    /// An array of type `code`.
    fn array(&mut self, code: i32, desc: &ArrayDesc) -> Result<IdlValue, ErrorsJSL> {
        let n = desc.nelements;
        let dims = desc.shape()?;
        let value = match code {
            1 | 3 | 4 | 5 | 6 | 9 | 13 | 14 | 15 => {
                if code == 1 {
                    self.long()?; // the byte count, repeated
                }
                let (kind, width, complex) = match code {
                    1 => (IdlType::Byte, 1, false),
                    3 => (IdlType::Long, 4, false),
                    4 => (IdlType::Float, 4, false),
                    5 => (IdlType::Double, 8, false),
                    6 => (IdlType::Complex, 4, true),
                    9 => (IdlType::DComplex, 8, true),
                    13 => (IdlType::ULong, 4, false),
                    14 => (IdlType::Long64, 8, false),
                    _ => (IdlType::ULong64, 8, false),
                };
                let values = n.checked_mul(width * if complex { 2 } else { 1 }).ok_or_else(|| bad("IDL save file: array too large"))?;
                let raw = self.take(values)?;
                let one = |c: &[u8]| -> f64 {
                    match (code, width) {
                        (1, _) => c[0] as f64,
                        (3, _) => i32::from_be_bytes(c.try_into().expect("4 bytes")) as f64,
                        (13, _) => u32::from_be_bytes(c.try_into().expect("4 bytes")) as f64,
                        (14, _) => i64::from_be_bytes(c.try_into().expect("8 bytes")) as f64,
                        (15, _) => u64::from_be_bytes(c.try_into().expect("8 bytes")) as f64,
                        (_, 4) => f32::from_be_bytes(c.try_into().expect("4 bytes")) as f64,
                        _ => f64::from_be_bytes(c.try_into().expect("8 bytes")),
                    }
                };
                let all: Vec<f64> = raw.chunks_exact(width).map(one).collect();
                if complex {
                    IdlValue::Number { kind, dims, real: all.iter().step_by(2).copied().collect(), imag: Some(all.iter().skip(1).step_by(2).copied().collect()) }
                } else {
                    IdlValue::Number { kind, dims, real: all, imag: None }
                }
            }
            2 | 12 => {
                // Two-byte integers occupy four bytes each; the value is the low half.
                let total = n.checked_mul(4).ok_or_else(|| bad("IDL save file: array too large"))?;
                let raw = self.take(total)?;
                let real = raw
                    .chunks_exact(4)
                    .map(|c| if code == 2 { i16::from_be_bytes([c[2], c[3]]) as f64 } else { u16::from_be_bytes([c[2], c[3]]) as f64 })
                    .collect();
                IdlValue::Number { kind: if code == 2 { IdlType::Int } else { IdlType::UInt }, dims, real, imag: None }
            }
            7 => {
                if n > self.b.len() {
                    return Err(bad("IDL save file: array larger than its record"));
                }
                let data = (0..n).map(|_| self.string_data()).collect::<Result<Vec<_>, _>>()?;
                IdlValue::Str { dims, data }
            }
            10 | 11 => {
                if n > self.b.len() {
                    return Err(bad("IDL save file: array larger than its record"));
                }
                let items = (0..n).map(|_| self.data(code)).collect::<Result<Vec<_>, _>>()?;
                IdlValue::Objects { dims, items }
            }
            _ => return Err(bad("IDL save file: unsupported array type")),
        };
        self.align();
        Ok(value)
    }

    fn structure(&mut self, desc: &ArrayDesc, sd: &StructDesc, depth: usize) -> Result<IdlValue, ErrorsJSL> {
        if depth > MAX_DEPTH {
            return Err(bad("IDL save file: structure nesting too deep"));
        }
        let dims = desc.shape()?;
        if desc.nelements > self.b.len() {
            return Err(bad("IDL save file: array larger than its record"));
        }
        let mut elements = Vec::with_capacity(desc.nelements);
        for _ in 0..desc.nelements {
            let mut row = Vec::with_capacity(sd.tags.len());
            for t in &sd.tags {
                row.push(if t.structure {
                    let (Some(a), Some(s)) = (t.arr.as_ref(), t.sub.as_ref()) else {
                        return Err(bad("IDL save file: a structure tag has no descriptor"));
                    };
                    self.structure(a, s, depth + 1)?
                } else if t.array {
                    let a = t.arr.as_ref().ok_or_else(|| bad("IDL save file: an array tag has no descriptor"))?;
                    self.array(t.typecode, a)?
                } else {
                    self.data(t.typecode)?
                });
            }
            elements.push(row);
        }
        Ok(IdlValue::Struct { name: sd.name.clone(), dims, fields: sd.tags.iter().map(|t| t.name.clone()).collect(), elements })
    }

    /// The type descriptor and value of a `VARIABLE` or `HEAP_DATA` record; `None` for a null.
    fn typed_value(&mut self) -> Result<Option<IdlValue>, ErrorsJSL> {
        let td = self.type_desc()?;
        if td.typecode == 0 {
            return if self.pos == self.b.len() { Ok(None) } else { Err(bad("IDL save file: unexpected type code 0")) };
        }
        if self.long()? != 7 {
            return Err(bad("IDL save file: VARSTART is not 7"));
        }
        Ok(Some(if let Some((a, s)) = &td.structure {
            self.structure(a, s, 0)?
        } else if let Some(a) = &td.array {
            self.array(td.typecode, a)?
        } else {
            self.data(td.typecode)?
        }))
    }
}

fn resolve(v: &IdlValue, heap: &HashMap<i32, IdlValue>, depth: usize) -> Result<IdlValue, ErrorsJSL> {
    if depth > MAX_DEPTH {
        return Err(bad("IDL save file: pointers nest too deeply or form a cycle"));
    }
    Ok(match v {
        IdlValue::Pointer(0) => IdlValue::Null,
        IdlValue::Pointer(i) => match heap.get(i) {
            Some(target) => resolve(target, heap, depth + 1)?,
            None => IdlValue::Null,
        },
        IdlValue::Objects { dims, items } => IdlValue::Objects { dims: dims.clone(), items: items.iter().map(|x| resolve(x, heap, depth + 1)).collect::<Result<_, _>>()? },
        IdlValue::Struct { name, dims, fields, elements } => IdlValue::Struct {
            name: name.clone(),
            dims: dims.clone(),
            fields: fields.clone(),
            elements: elements.iter().map(|row| row.iter().map(|x| resolve(x, heap, depth + 1)).collect::<Result<Vec<_>, _>>()).collect::<Result<_, _>>()?,
        },
        other => other.clone(),
    })
}

const END_MARKER: i32 = 6;

// ANCHOR: readsav
/// Parses an IDL save file (SciPy's `readsav`): the variables in file order, pointers replaced
/// by what they point to, and the descriptive records. A compressed file (format code `\0\x06`)
/// is expanded record by record. Record types the reader does not use, such as `COMPILED` and
/// `PROMOTE64`, are skipped by their next-record offsets, where SciPy refuses some of them.
pub fn idl_decode(bytes: &[u8]) -> Result<IdlSave, ErrorsJSL> {
    if bytes.len() < 4 || &bytes[..2] != b"SR" {
        return Err(bad("IDL save file: invalid signature"));
    }
    let compressed = match &bytes[2..4] {
        [0, 4] => false,
        [0, 6] => true,
        _ => return Err(bad("IDL save file: invalid record format")),
    };
    // Split into records: (type, body).
    let mut records: Vec<(i32, Vec<u8>)> = Vec::new();
    let mut pos = 4usize;
    loop {
        let header = bytes.get(pos..pos + 16).ok_or_else(|| bad("IDL save file: truncated before the end marker"))?;
        let rectype = i32::from_be_bytes(header[0..4].try_into().expect("4 bytes"));
        let next = u32::from_be_bytes(header[4..8].try_into().expect("4 bytes")) as u64 + ((u32::from_be_bytes(header[8..12].try_into().expect("4 bytes")) as u64) << 32);
        if rectype == END_MARKER {
            break;
        }
        let next = usize::try_from(next).map_err(|_| bad("IDL save file: record offset too large"))?;
        if next < pos + 16 || next > bytes.len() {
            return Err(bad("IDL save file: a record's next-record offset is outside the file"));
        }
        let body = &bytes[pos + 16..next];
        records.push((rectype, if compressed { zlib_decompress(body)? } else { body.to_vec() }));
        pos = next;
    }
    let mut defs: HashMap<String, Rc<StructDesc>> = HashMap::new();
    let mut info = IdlInfo::default();
    let mut raw: Vec<(String, IdlValue)> = Vec::new();
    let mut heap: HashMap<i32, IdlValue> = HashMap::new();
    for (rectype, body) in &records {
        let mut r = Rd { b: body, pos: 0, defs: &mut defs };
        match rectype {
            2 => {
                let name = r.string()?;
                let value = r.typed_value()?.unwrap_or(IdlValue::Null);
                raw.push((name, value));
            }
            16 => {
                let index = r.long()?;
                r.skip(4)?;
                heap.insert(index, r.typed_value()?.unwrap_or(IdlValue::Null));
            }
            10 => {
                r.skip(4 * 256)?;
                info.date = Some(r.string()?);
                info.user = Some(r.string()?);
                info.host = Some(r.string()?);
            }
            14 => {
                info.format = Some(r.long()?);
                info.arch = Some(r.string()?);
                info.os = Some(r.string()?);
                info.release = Some(r.string()?);
            }
            13 => {
                info.author = Some(r.string()?);
                info.title = Some(r.string()?);
                info.idcode = Some(r.string()?);
            }
            19 => info.notice = Some(r.string()?),
            20 => info.description = Some(r.string_data()?),
            _ => {}
        }
    }
    let variables = raw.iter().map(|(n, v)| Ok((n.clone(), resolve(v, &heap, 0)?))).collect::<Result<Vec<_>, ErrorsJSL>>()?;
    Ok(IdlSave { variables, info })
}
// ANCHOR_END: readsav

/// Reads an IDL save file.
pub fn read_idl_file(path: impl AsRef<Path>) -> Result<IdlSave, ErrorsJSL> {
    idl_decode(&std::fs::read(path).map_err(|_| ErrorsJSL::RuntimeError("could not read the IDL save file"))?)
}
