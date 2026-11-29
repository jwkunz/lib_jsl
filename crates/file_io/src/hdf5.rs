//! A reader for HDF5 files (the format under MATLAB v7.3 `.mat` files and NetCDF-4 `.nc` files):
//! groups, datasets, attributes and their data, without the HDF5 library.
//!
//! Supported: superblock versions 0 to 3 (and a user block, as MATLAB writes); object headers of
//! version 1 and 2 with continuation blocks; groups by symbol table (version 1 B-tree and local
//! heap) or by link messages; datasets with compact, contiguous or chunked storage (version 1
//! B-tree chunk index) and the deflate and shuffle filters; fixed-point, floating-point, string,
//! bitfield, enumeration, compound, reference and variable-length string datatypes; attributes in
//! the object header. Not supported (reported as errors): dense link and attribute storage (more
//! than eight links or attributes in a version 2 object header), the chunk indexes of the newest
//! format (fixed and extensible arrays, version 2 B-trees), external and virtual storage, other
//! filters, and writing.
//!
//! See the book entry [Scientific data files](https://jwkunz.github.io/lib_jsl/book/foundations/scientific-files.html#hdf5-files).

use crate::deflate::zlib_decompress;
use lib_jsl_core::ErrorsJSL;
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn bad(msg: &'static str) -> ErrorsJSL {
    ErrorsJSL::InvalidInputRange(msg)
}

/// The value of an element of an HDF5 datatype.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum H5Value {
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    /// A reference to an object, by the address of its header (see [`Hdf5File::object_at`]).
    Reference(u64),
    /// A compound value: its members in order.
    Compound(Vec<(String, H5Value)>),
    /// An enumeration value: its integer and, when known, its name.
    Enum(i64, Option<String>),
    /// A variable-length sequence (not of characters).
    Sequence(Vec<H5Value>),
}

/// The class of an HDF5 datatype, with what is needed to decode its elements.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum H5Type {
    Int { size: usize, signed: bool, big_endian: bool },
    Float { size: usize, big_endian: bool },
    /// A fixed-length string of `size` bytes.
    FixedString { size: usize },
    /// A variable-length string (stored in the global heap).
    VarString,
    Reference,
    Compound { size: usize, members: Vec<(String, usize, H5Type)> },
    Enum { base: Box<H5Type>, names: Vec<(String, i64)> },
    /// A variable-length sequence of the base type.
    VarSequence(Box<H5Type>),
    /// A bitfield of `size` bytes.
    Bitfield { size: usize },
    /// Opaque bytes.
    Opaque { size: usize },
}

impl H5Type {
    /// The size of an element in bytes.
    pub fn size(&self) -> usize {
        match self {
            H5Type::Int { size, .. } | H5Type::Float { size, .. } | H5Type::FixedString { size } | H5Type::Compound { size, .. } | H5Type::Bitfield { size } | H5Type::Opaque { size } => *size,
            H5Type::VarString | H5Type::VarSequence(_) => 16,
            H5Type::Reference => 8,
            H5Type::Enum { base, .. } => base.size(),
        }
    }
}

/// An attribute or the data of a dataset: its shape (HDF5's, row-major; empty for a scalar), its
/// type and its elements in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct H5Array {
    pub shape: Vec<usize>,
    pub dtype: H5Type,
    pub values: Vec<H5Value>,
}

impl H5Array {
    /// The elements as `f64` (integers, floats and enumerations; `None` for other types).
    pub fn to_f64(&self) -> Option<Vec<f64>> {
        self.values
            .iter()
            .map(|v| match v {
                H5Value::Int(i) | H5Value::Enum(i, _) => Some(*i as f64),
                H5Value::UInt(u) => Some(*u as f64),
                H5Value::Float(f) => Some(*f),
                _ => None,
            })
            .collect()
    }

    /// The elements as strings, if they are all strings.
    pub fn to_strings(&self) -> Option<Vec<String>> {
        self.values.iter().map(|v| if let H5Value::Str(s) = v { Some(s.clone()) } else { None }).collect()
    }
}

/// A group: a named collection of groups and datasets, in the order the file lists them.
#[derive(Clone, Debug)]
pub struct H5Group {
    pub attributes: Vec<(String, H5Array)>,
    pub members: Vec<(String, H5Object)>,
}

/// A dataset: its attributes and its data.
#[derive(Clone, Debug)]
pub struct H5Dataset {
    pub attributes: Vec<(String, H5Array)>,
    pub data: H5Array,
}

/// An object of the file.
#[derive(Clone, Debug)]
pub enum H5Object {
    Group(H5Group),
    Dataset(H5Dataset),
}

impl H5Object {
    pub fn attributes(&self) -> &[(String, H5Array)] {
        match self {
            H5Object::Group(g) => &g.attributes,
            H5Object::Dataset(d) => &d.attributes,
        }
    }

    /// An attribute by name.
    pub fn attribute(&self, name: &str) -> Option<&H5Array> {
        self.attributes().iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }
}

impl H5Group {
    /// A member by name.
    pub fn get(&self, name: &str) -> Option<&H5Object> {
        self.members.iter().find(|(n, _)| n == name).map(|(_, o)| o)
    }

    /// A member by a `/`-separated path.
    pub fn path(&self, path: &str) -> Option<&H5Object> {
        let mut parts = path.split('/').filter(|p| !p.is_empty());
        let mut cur = self.get(parts.next()?)?;
        for p in parts {
            match cur {
                H5Object::Group(g) => cur = g.get(p)?,
                H5Object::Dataset(_) => return None,
            }
        }
        Some(cur)
    }
}

/// A parsed HDF5 file: the tree of objects under the root group, and the object a reference
/// points to.
#[derive(Clone, Debug)]
pub struct Hdf5File {
    pub root: H5Group,
    /// The objects by the address of their headers, for references: those reachable from the root.
    objects: HashMap<u64, H5Object>,
    /// The link name each object was first reached by.
    names: HashMap<u64, String>,
}

impl Hdf5File {
    /// The name (the last component of the first path to it) of the object a reference points to.
    pub fn name_of(&self, reference: u64) -> Option<&str> {
        self.names.get(&reference).map(String::as_str)
    }

    /// The object a reference points to.
    pub fn object_at(&self, reference: u64) -> Option<&H5Object> {
        self.objects.get(&reference)
    }
}

// ---------------------------------------------------------------------------- low-level parsing

struct Reader<'a> {
    b: &'a [u8],
    /// The base address: addresses in the file are relative to it (after a user block).
    base: usize,
    offset_size: usize,
    length_size: usize,
}

fn le(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0u64, |a, &b| (a << 8) | b as u64)
}

impl<'a> Reader<'a> {
    fn slice(&self, addr: usize, len: usize) -> Result<&'a [u8], ErrorsJSL> {
        let start = self.base.checked_add(addr).ok_or_else(|| bad("HDF5: address overflow"))?;
        let end = start.checked_add(len).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("HDF5: truncated file or bad address"))?;
        Ok(&self.b[start..end])
    }

    fn uint(&self, addr: usize, n: usize) -> Result<u64, ErrorsJSL> {
        Ok(le(self.slice(addr, n)?))
    }

    fn offset(&self, addr: usize) -> Result<u64, ErrorsJSL> {
        self.uint(addr, self.offset_size)
    }

    fn undefined(&self, v: u64) -> bool {
        v == u64::MAX >> (64 - 8 * self.offset_size.min(8) as u32)
    }
}

/// A cursor over a message's bytes.
struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ErrorsJSL> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("HDF5: truncated message"))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u(&mut self, n: usize) -> Result<u64, ErrorsJSL> {
        Ok(le(self.take(n)?))
    }
}

#[derive(Clone, Debug)]
struct Message {
    kind: u16,
    data: Vec<u8>,
}

/// All the messages of the object header at `addr`, following continuations.
fn read_messages(r: &Reader, addr: usize) -> Result<Vec<Message>, ErrorsJSL> {
    let mut out = Vec::new();
    let head = r.slice(addr, 4)?;
    if head == b"OHDR" {
        let version = r.uint(addr + 4, 1)?;
        if version != 2 {
            return Err(bad("HDF5: unsupported object header version"));
        }
        let flags = r.uint(addr + 5, 1)? as u8;
        let mut p = addr + 6;
        if flags & 0x20 != 0 {
            p += 16; // access, modification, change and birth times
        }
        if flags & 0x10 != 0 {
            p += 4; // maximum compact and minimum dense attribute counts
        }
        let size_bytes = 1usize << (flags & 3);
        let chunk0 = r.uint(p, size_bytes)? as usize;
        p += size_bytes;
        let track_order = flags & 4 != 0;
        let mut chunks = vec![(p, chunk0)];
        let mut seen = 0;
        while let Some((start, len)) = chunks.pop() {
            seen += 1;
            if seen > 1000 {
                return Err(bad("HDF5: too many continuation blocks"));
            }
            let data = r.slice(start, len)?;
            let mut q = 0;
            // Messages fill the chunk up to its 4-byte checksum.
            while q + 4 + usize::from(track_order) * 2 <= len.saturating_sub(4) {
                let kind = data[q] as u16;
                let size = u16::from_le_bytes([data[q + 1], data[q + 2]]) as usize;
                q += 4 + usize::from(track_order) * 2;
                if kind == 0 && size == 0 {
                    continue;
                }
                let body = data.get(q..q + size).ok_or_else(|| bad("HDF5: truncated object header message"))?;
                q += size;
                if kind == 0x10 {
                    let mut c = Cur { b: body, p: 0 };
                    let a = c.u(r.offset_size)? as usize;
                    let l = c.u(r.length_size)? as usize;
                    // A continuation block of version 2 starts with "OCHK" and ends with a checksum.
                    if r.slice(a, 4)? != b"OCHK" {
                        return Err(bad("HDF5: bad continuation block"));
                    }
                    chunks.push((a + 4, l - 4));
                    // The chunk's own length excludes the signature; the checksum is within it.
                } else {
                    out.push(Message { kind, data: body.to_vec() });
                }
            }
        }
    } else {
        let version = r.uint(addr, 1)?;
        if version != 1 {
            return Err(bad("HDF5: unsupported object header version"));
        }
        let count = r.uint(addr + 2, 2)? as usize;
        let size = r.uint(addr + 8, 4)? as usize;
        let mut chunks = vec![(addr + 16, size)];
        let mut n = 0;
        while let Some((start, len)) = chunks.pop() {
            let data = r.slice(start, len)?;
            let mut q = 0;
            while q + 8 <= len && n < count {
                let kind = u16::from_le_bytes([data[q], data[q + 1]]);
                let size = u16::from_le_bytes([data[q + 2], data[q + 3]]) as usize;
                q += 8;
                n += 1;
                let body = data.get(q..q + size).ok_or_else(|| bad("HDF5: truncated object header message"))?;
                q += size;
                if kind == 0x10 {
                    let mut c = Cur { b: body, p: 0 };
                    let a = c.u(r.offset_size)? as usize;
                    let l = c.u(r.length_size)? as usize;
                    chunks.push((a, l));
                } else if kind != 0 {
                    out.push(Message { kind, data: body.to_vec() });
                }
            }
        }
    }
    Ok(out)
}

fn parse_datatype(c: &mut Cur) -> Result<H5Type, ErrorsJSL> {
    let first = c.u(1)? as u8;
    let (class, version) = (first & 0x0f, first >> 4);
    let bits = c.u(3)? as u32;
    let size = c.u(4)? as usize;
    Ok(match class {
        0 => {
            c.take(4)?; // bit offset and precision
            H5Type::Int { size, signed: bits & 8 != 0, big_endian: bits & 1 != 0 }
        }
        1 => {
            c.take(12)?;
            H5Type::Float { size, big_endian: bits & 1 != 0 }
        }
        3 => H5Type::FixedString { size },
        4 => {
            c.take(4)?;
            H5Type::Bitfield { size }
        }
        5 => {
            let tag_len = (bits & 0xff) as usize;
            c.take(tag_len)?;
            H5Type::Opaque { size }
        }
        6 => {
            let n = (bits & 0xffff) as usize;
            let mut members = Vec::new();
            for _ in 0..n {
                let start = c.p;
                let name_end = c.b[start..].iter().position(|&b| b == 0).ok_or_else(|| bad("HDF5: unterminated member name"))?;
                let name = String::from_utf8_lossy(&c.b[start..start + name_end]).into_owned();
                c.p = start + if version < 3 { (name_end + 1).div_ceil(8) * 8 } else { name_end + 1 };
                let offset = if version >= 3 {
                    // The offset takes as many bytes as the compound's size needs.
                    let bytes = (size.max(1).ilog2() as usize) / 8 + 1;
                    c.u(bytes.min(4))? as usize
                } else {
                    c.u(4)? as usize
                };
                if version == 1 {
                    c.take(4 + 4 + 4 + 16)?; // dimensionality, reserved, permutation, sizes
                }
                let t = parse_datatype(c)?;
                members.push((name, offset, t));
            }
            H5Type::Compound { size, members }
        }
        7 => H5Type::Reference,
        8 => {
            let n = (bits & 0xffff) as usize;
            let base = parse_datatype(c)?;
            let mut names = Vec::new();
            for _ in 0..n {
                let start = c.p;
                let end = c.b[start..].iter().position(|&b| b == 0).ok_or_else(|| bad("HDF5: unterminated enum name"))?;
                names.push(String::from_utf8_lossy(&c.b[start..start + end]).into_owned());
                c.p = start + if version < 3 { (end + 1).div_ceil(8) * 8 } else { end + 1 };
            }
            let mut out = Vec::new();
            for name in names {
                let raw = c.take(base.size())?;
                let signed = matches!(base, H5Type::Int { signed: true, .. });
                out.push((name, int_from(raw, signed, matches!(base, H5Type::Int { big_endian: true, .. }))));
            }
            H5Type::Enum { base: Box::new(base), names: out }
        }
        9 => {
            let is_string = bits & 0xf == 1;
            let base = parse_datatype(c)?;
            if is_string { H5Type::VarString } else { H5Type::VarSequence(Box::new(base)) }
        }
        _ => return Err(bad("HDF5: unsupported datatype class")),
    })
}

fn int_from(raw: &[u8], signed: bool, big: bool) -> i64 {
    let mut bytes = raw.to_vec();
    if big {
        bytes.reverse();
    }
    let u = le(&bytes);
    let bits = 8 * bytes.len().min(8);
    if signed && bits < 64 && u >> (bits - 1) & 1 == 1 { (u as i64) - (1i64 << bits) } else { u as i64 }
}

fn parse_dataspace(data: &[u8], r: &Reader) -> Result<Vec<usize>, ErrorsJSL> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u(1)?;
    let rank = c.u(1)? as usize;
    let flags = c.u(1)?;
    let kind = if version >= 2 { c.u(1)? } else { c.take(1)?; 1 };
    if version == 1 {
        c.take(4)?;
    }
    if kind == 2 {
        return Ok(vec![0]); // null dataspace: no elements
    }
    let _ = flags;
    (0..rank).map(|_| c.u(r.length_size).map(|v| v as usize)).collect()
}

/// A fixed-point or other raw element as a [`H5Value`].
fn decode_element(raw: &[u8], t: &H5Type, r: &Reader) -> Result<H5Value, ErrorsJSL> {
    Ok(match t {
        H5Type::Int { signed, big_endian, .. } => {
            let v = int_from(raw, *signed, *big_endian);
            if *signed || raw.len() < 8 { H5Value::Int(v) } else { H5Value::UInt(v as u64) }
        }
        H5Type::Float { size, big_endian } => {
            let mut b = raw.to_vec();
            if *big_endian {
                b.reverse();
            }
            match size {
                4 => H5Value::Float(f32::from_le_bytes(b[..4].try_into().expect("4")) as f64),
                8 => H5Value::Float(f64::from_le_bytes(b[..8].try_into().expect("8"))),
                2 => H5Value::Float(half(u16::from_le_bytes([b[0], b[1]]))),
                _ => return Err(bad("HDF5: unsupported floating-point size")),
            }
        }
        H5Type::FixedString { .. } => {
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            H5Value::Str(String::from_utf8_lossy(&raw[..end]).into_owned())
        }
        H5Type::Reference => H5Value::Reference(le(raw)),
        H5Type::Bitfield { .. } | H5Type::Opaque { .. } => H5Value::UInt(le(&raw[..raw.len().min(8)])),
        H5Type::Enum { base, names } => {
            let v = match decode_element(raw, base, r)? {
                H5Value::Int(i) => i,
                H5Value::UInt(u) => u as i64,
                _ => 0,
            };
            H5Value::Enum(v, names.iter().find(|(_, x)| *x == v).map(|(n, _)| n.clone()))
        }
        H5Type::Compound { members, .. } => {
            let mut out = Vec::new();
            for (name, offset, mt) in members {
                let end = offset + mt.size();
                let part = raw.get(*offset..end).ok_or_else(|| bad("HDF5: compound member outside its element"))?;
                out.push((name.clone(), decode_element(part, mt, r)?));
            }
            H5Value::Compound(out)
        }
        H5Type::VarString | H5Type::VarSequence(_) => {
            // (length, global heap address, object index).
            let n = u32::from_le_bytes(raw[..4].try_into().expect("4")) as usize;
            let addr = le(&raw[4..4 + r.offset_size]) as usize;
            let index = u32::from_le_bytes(raw[4 + r.offset_size..8 + r.offset_size].try_into().expect("4")) as usize;
            let bytes = if n == 0 { Vec::new() } else { global_heap_object(r, addr, index)? };
            match t {
                H5Type::VarString => H5Value::Str(String::from_utf8_lossy(&bytes[..n.min(bytes.len())]).into_owned()),
                H5Type::VarSequence(base) => {
                    let w = base.size();
                    H5Value::Sequence((0..n).map(|i| decode_element(&bytes[i * w..(i + 1) * w], base, r)).collect::<Result<_, _>>()?)
                }
                _ => unreachable!(),
            }
        }
    })
}

fn half(h: u16) -> f64 {
    let (exp, frac) = ((h >> 10) & 0x1f, (h & 0x3ff) as f64);
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    sign * match exp {
        0 => frac * 2f64.powi(-24),
        31 => if frac == 0.0 { f64::INFINITY } else { f64::NAN },
        _ => (1.0 + frac / 1024.0) * 2f64.powi(exp as i32 - 15),
    }
}

/// An object of the global heap collection at `addr`.
fn global_heap_object(r: &Reader, addr: usize, index: usize) -> Result<Vec<u8>, ErrorsJSL> {
    if r.slice(addr, 4)? != b"GCOL" {
        return Err(bad("HDF5: bad global heap collection"));
    }
    let size = r.uint(addr + 8, r.length_size)? as usize;
    let mut p = addr + 8 + r.length_size;
    let end = addr + size;
    while p + 8 + r.length_size <= end {
        let idx = r.uint(p, 2)? as usize;
        let len = r.uint(p + 8, r.length_size)? as usize;
        if idx == 0 {
            break;
        }
        let data_at = p + 8 + r.length_size;
        if idx == index {
            return Ok(r.slice(data_at, len)?.to_vec());
        }
        p = data_at + len.div_ceil(8) * 8;
    }
    Err(bad("HDF5: global heap object not found"))
}

#[derive(Clone, Debug)]
enum Layout {
    Compact(Vec<u8>),
    Contiguous { addr: u64, size: u64 },
    Chunked { btree: u64, chunk: Vec<usize> },
}

#[derive(Clone, Debug)]
struct Filter {
    id: u16,
    values: Vec<u32>,
}

fn parse_layout(data: &[u8], r: &Reader) -> Result<Layout, ErrorsJSL> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u(1)?;
    match version {
        3 => {
            let class = c.u(1)?;
            match class {
                0 => {
                    let n = c.u(2)? as usize;
                    Ok(Layout::Compact(c.take(n)?.to_vec()))
                }
                1 => Ok(Layout::Contiguous { addr: c.u(r.offset_size)?, size: c.u(r.length_size)? }),
                2 => {
                    let dim = c.u(1)? as usize;
                    let btree = c.u(r.offset_size)?;
                    let chunk = (0..dim).map(|_| c.u(4).map(|v| v as usize)).collect::<Result<Vec<_>, _>>()?;
                    Ok(Layout::Chunked { btree, chunk })
                }
                _ => Err(bad("HDF5: unsupported data layout class")),
            }
        }
        1 | 2 => {
            let dim = c.u(1)? as usize;
            let class = c.u(1)?;
            c.take(5)?;
            let addr = if class != 0 { c.u(r.offset_size)? } else { 0 };
            let dims = (0..dim).map(|_| c.u(4).map(|v| v as usize)).collect::<Result<Vec<_>, _>>()?;
            match class {
                1 => Ok(Layout::Contiguous { addr, size: dims.iter().product::<usize>() as u64 }),
                2 => Ok(Layout::Chunked { btree: addr, chunk: dims }),
                _ => {
                    let n = c.u(4)? as usize;
                    Ok(Layout::Compact(c.take(n)?.to_vec()))
                }
            }
        }
        _ => Err(bad("HDF5: unsupported data layout version (the newest chunk indexes are not supported)")),
    }
}

fn parse_filters(data: &[u8]) -> Result<Vec<Filter>, ErrorsJSL> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u(1)?;
    let n = c.u(1)? as usize;
    if version == 1 {
        c.take(6)?;
    }
    let mut out = Vec::new();
    for _ in 0..n {
        let id = c.u(2)? as u16;
        let name_len = if version == 1 || id >= 256 { c.u(2)? as usize } else { 0 };
        let _flags = c.u(2)?;
        let nvalues = c.u(2)? as usize;
        if name_len > 0 {
            c.take(if version == 1 { name_len.div_ceil(8) * 8 } else { name_len })?;
        }
        let values = (0..nvalues).map(|_| c.u(4).map(|v| v as u32)).collect::<Result<Vec<_>, _>>()?;
        if version == 1 && nvalues % 2 == 1 {
            c.take(4)?;
        }
        out.push(Filter { id, values });
    }
    Ok(out)
}

/// The raw bytes of a chunk, with its filters undone (in reverse order).
fn unfilter(mut bytes: Vec<u8>, filters: &[Filter], mask: u32, element: usize) -> Result<Vec<u8>, ErrorsJSL> {
    for (k, f) in filters.iter().enumerate().rev() {
        if mask >> k & 1 == 1 {
            continue;
        }
        match f.id {
            1 => bytes = zlib_decompress(&bytes)?,
            2 => {
                // Shuffle: the bytes of each element were stored byte-plane by byte-plane.
                let size = f.values.first().copied().unwrap_or(element as u32) as usize;
                if size > 1 && bytes.len().is_multiple_of(size) {
                    let n = bytes.len() / size;
                    let mut out = vec![0u8; bytes.len()];
                    for b in 0..size {
                        for i in 0..n {
                            out[i * size + b] = bytes[b * n + i];
                        }
                    }
                    bytes = out;
                }
            }
            3 => {
                // Fletcher-32: a checksum after the data.
                bytes.truncate(bytes.len().saturating_sub(4));
            }
            _ => return Err(bad("HDF5: unsupported filter (only deflate, shuffle and Fletcher-32 are read)")),
        }
    }
    Ok(bytes)
}

/// A chunk: its offsets, address, size and filter mask.
type Chunk = (Vec<usize>, usize, usize, u32);

/// The chunks of a dataset from its version 1 B-tree: `(chunk offsets, address, size, filter mask)`.
fn chunk_index(r: &Reader, root: u64, dims: usize) -> Result<Vec<Chunk>, ErrorsJSL> {
    let mut out = Vec::new();
    let mut stack = vec![root as usize];
    let mut guard = 0;
    while let Some(node) = stack.pop() {
        guard += 1;
        if guard > 1_000_000 {
            return Err(bad("HDF5: chunk index too large"));
        }
        if r.slice(node, 4)? != b"TREE" {
            return Err(bad("HDF5: bad chunk B-tree node"));
        }
        let (kind, level, used) = (r.uint(node + 4, 1)?, r.uint(node + 5, 1)?, r.uint(node + 6, 2)? as usize);
        if kind != 1 {
            return Err(bad("HDF5: unexpected B-tree type"));
        }
        let key_size = 8 + 8 * dims;
        let mut p = node + 8 + 2 * r.offset_size;
        for _ in 0..used {
            let size = r.uint(p, 4)? as usize;
            let mask = r.uint(p + 4, 4)? as u32;
            let offsets: Vec<usize> = (0..dims).map(|d| r.uint(p + 8 + 8 * d, 8).map(|v| v as usize)).collect::<Result<_, _>>()?;
            let child = r.offset(p + key_size)? as usize;
            if level == 0 {
                out.push((offsets, child, size, mask));
            } else {
                stack.push(child);
            }
            p += key_size + r.offset_size;
        }
    }
    Ok(out)
}

/// The elements of a dataset.
fn read_data(r: &Reader, messages: &[Message]) -> Result<H5Array, ErrorsJSL> {
    let find = |k: u16| messages.iter().find(|m| m.kind == k);
    let space = find(0x01).ok_or_else(|| bad("HDF5: a dataset without a dataspace"))?;
    let shape = parse_dataspace(&space.data, r)?;
    let dtype_msg = find(0x03).ok_or_else(|| bad("HDF5: a dataset without a datatype"))?;
    let dtype = parse_datatype(&mut Cur { b: &dtype_msg.data, p: 0 })?;
    let layout = parse_layout(&find(0x08).ok_or_else(|| bad("HDF5: a dataset without a layout"))?.data, r)?;
    let filters = match find(0x0b) {
        Some(m) => parse_filters(&m.data)?,
        None => Vec::new(),
    };
    let n: usize = shape.iter().product();
    let es = dtype.size();
    let total = n.checked_mul(es).filter(|&t| t <= 1 << 36).ok_or_else(|| bad("HDF5: dataset too large"))?;
    let raw: Vec<u8> = match layout {
        Layout::Compact(d) => d,
        Layout::Contiguous { addr, size } => {
            if r.undefined(addr) || n == 0 {
                vec![0; total]
            } else {
                r.slice(addr as usize, (size as usize).min(total).max(total))?.to_vec()
            }
        }
        Layout::Chunked { btree, chunk } => {
            let rank = shape.len();
            let mut out = vec![0u8; total];
            if !r.undefined(btree) && n > 0 {
                let chunk_dims = &chunk[..rank];
                let chunk_elems: usize = chunk_dims.iter().product();
                for (offsets, addr, size, mask) in chunk_index(r, btree, rank + 1)? {
                    let bytes = unfilter(r.slice(addr, size)?.to_vec(), &filters, mask, es)?;
                    if bytes.len() < chunk_elems * es {
                        return Err(bad("HDF5: a chunk is smaller than its shape"));
                    }
                    // Copy the chunk into the array, clipping at the edge.
                    let mut idx = vec![0usize; rank];
                    for e in 0..chunk_elems {
                        let mut lin = 0;
                        let mut inside = true;
                        for d in 0..rank {
                            let pos = offsets[d] + idx[d];
                            if pos >= shape[d] {
                                inside = false;
                                break;
                            }
                            lin = lin * shape[d] + pos;
                        }
                        if inside {
                            out[lin * es..(lin + 1) * es].copy_from_slice(&bytes[e * es..(e + 1) * es]);
                        }
                        for d in (0..rank).rev() {
                            idx[d] += 1;
                            if idx[d] < chunk_dims[d] {
                                break;
                            }
                            idx[d] = 0;
                        }
                    }
                }
            }
            out
        }
    };
    if raw.len() < total {
        return Err(bad("HDF5: less data than the dataspace needs"));
    }
    let values = (0..n).map(|i| decode_element(&raw[i * es..(i + 1) * es], &dtype, r)).collect::<Result<Vec<_>, _>>()?;
    let shape = if shape == [0usize] && n == 0 && space.data.first() == Some(&2) { vec![0] } else { shape };
    Ok(H5Array { shape, dtype, values })
}

fn read_attribute(data: &[u8], r: &Reader) -> Result<(String, H5Array), ErrorsJSL> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u(1)?;
    if version == 1 {
        c.take(1)?;
    } else {
        c.take(1)?; // flags
    }
    let (name_size, type_size, space_size) = (c.u(2)? as usize, c.u(2)? as usize, c.u(2)? as usize);
    if version == 3 {
        c.take(1)?;
    }
    let pad = |n: usize| if version == 1 { n.div_ceil(8) * 8 } else { n };
    let name_bytes = c.take(pad(name_size))?;
    let name = String::from_utf8_lossy(&name_bytes[..name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len())]).into_owned();
    let type_bytes = c.take(pad(type_size))?;
    let dtype = parse_datatype(&mut Cur { b: type_bytes, p: 0 })?;
    let space_bytes = c.take(pad(space_size))?;
    let shape = parse_dataspace(space_bytes, r)?;
    let n: usize = shape.iter().product();
    let es = dtype.size();
    let raw = c.take(n * es).or_else(|_| if n == 0 { Ok(&data[0..0]) } else { Err(bad("HDF5: truncated attribute data")) })?;
    let values = (0..n).map(|i| decode_element(&raw[i * es..(i + 1) * es], &dtype, r)).collect::<Result<Vec<_>, _>>()?;
    Ok((name, H5Array { shape, dtype, values }))
}

/// The entries of a symbol table group: `(name, object header address)`.
fn symbol_table(r: &Reader, btree: usize, heap: usize) -> Result<Vec<(String, usize)>, ErrorsJSL> {
    if r.slice(heap, 4)? != b"HEAP" {
        return Err(bad("HDF5: bad local heap"));
    }
    let heap_data = r.offset(heap + 8 + r.length_size * 2)? as usize;
    let mut out = Vec::new();
    let mut stack = vec![btree];
    let mut guard = 0;
    while let Some(node) = stack.pop() {
        guard += 1;
        if guard > 100_000 {
            return Err(bad("HDF5: group index too large"));
        }
        if r.slice(node, 4)? != b"TREE" {
            return Err(bad("HDF5: bad group B-tree node"));
        }
        let (level, used) = (r.uint(node + 5, 1)?, r.uint(node + 6, 2)? as usize);
        let mut p = node + 8 + 2 * r.offset_size + r.length_size; // after the first key
        let mut children = Vec::new();
        for _ in 0..used {
            children.push(r.offset(p)? as usize);
            p += r.offset_size + r.length_size;
        }
        if level > 0 {
            stack.extend(children.into_iter().rev());
            continue;
        }
        for child in children {
            if r.slice(child, 4)? != b"SNOD" {
                return Err(bad("HDF5: bad symbol table node"));
            }
            let count = r.uint(child + 6, 2)? as usize;
            let entry_size = 2 * r.offset_size + 8 + 16;
            for e in 0..count {
                let at = child + 8 + e * entry_size;
                let name_off = r.offset(at)? as usize;
                let header = r.offset(at + r.offset_size)? as usize;
                let name_bytes = r.slice(heap_data + name_off, 1)?;
                let _ = name_bytes;
                // The name is NUL-terminated in the heap's data segment.
                let tail = &r.b[(r.base + heap_data + name_off).min(r.b.len())..];
                let end = tail.iter().position(|&b| b == 0).ok_or_else(|| bad("HDF5: unterminated name in the local heap"))?;
                out.push((String::from_utf8_lossy(&tail[..end]).into_owned(), header));
            }
        }
    }
    Ok(out)
}

/// A link message: `(name, address of the object header)` for hard links.
fn parse_link(data: &[u8], r: &Reader) -> Result<Option<(String, usize)>, ErrorsJSL> {
    let mut c = Cur { b: data, p: 0 };
    let _version = c.u(1)?;
    let flags = c.u(1)? as u8;
    let link_type = if flags & 8 != 0 { c.u(1)? } else { 0 };
    if flags & 4 != 0 {
        c.take(8)?; // creation order
    }
    if flags & 0x10 != 0 {
        c.take(1)?; // name encoding
    }
    let len_bytes = 1usize << (flags & 3);
    let name_len = c.u(len_bytes)? as usize;
    let name = String::from_utf8_lossy(c.take(name_len)?).into_owned();
    if link_type == 0 { Ok(Some((name, c.u(r.offset_size)? as usize))) } else { Ok(None) }
}

struct Loader<'a> {
    r: Reader<'a>,
    objects: HashMap<u64, H5Object>,
    names: HashMap<u64, String>,
    /// Addresses being loaded, against cycles.
    active: HashSet<usize>,
    count: usize,
}

impl Loader<'_> {
    fn load(&mut self, addr: usize) -> Result<H5Object, ErrorsJSL> {
        if let Some(o) = self.objects.get(&(addr as u64)) {
            return Ok(o.clone());
        }
        if !self.active.insert(addr) {
            return Err(bad("HDF5: a group contains itself"));
        }
        self.count += 1;
        if self.count > 200_000 {
            return Err(bad("HDF5: too many objects"));
        }
        let messages = read_messages(&self.r, addr)?;
        let mut attributes = Vec::new();
        for m in messages.iter().filter(|m| m.kind == 0x0c) {
            attributes.push(read_attribute(&m.data, &self.r)?);
        }
        if messages.iter().any(|m| m.kind == 0x15) {
            // An attribute info message with dense storage (an address that is not undefined).
            let mut c = Cur { b: &messages.iter().find(|m| m.kind == 0x15).expect("present").data, p: 0 };
            let _v = c.u(1)?;
            let f = c.u(1)?;
            if f & 1 != 0 {
                c.take(2)?;
            }
            let heap = c.u(self.r.offset_size)?;
            if !self.r.undefined(heap) {
                return Err(bad("HDF5: dense attribute storage is not supported"));
            }
        }
        let object = if messages.iter().any(|m| m.kind == 0x11 || m.kind == 0x06 || m.kind == 0x02) && !messages.iter().any(|m| m.kind == 0x08) {
            let mut links: Vec<(String, usize)> = Vec::new();
            if let Some(m) = messages.iter().find(|m| m.kind == 0x11) {
                let mut c = Cur { b: &m.data, p: 0 };
                let btree = c.u(self.r.offset_size)? as usize;
                let heap = c.u(self.r.offset_size)? as usize;
                links = symbol_table(&self.r, btree, heap)?;
            }
            for m in messages.iter().filter(|m| m.kind == 0x06) {
                if let Some(l) = parse_link(&m.data, &self.r)? {
                    links.push(l);
                }
            }
            if let Some(m) = messages.iter().find(|m| m.kind == 0x02) {
                // Link info: dense link storage is used when its fractal heap address is defined.
                let mut c = Cur { b: &m.data, p: 0 };
                let _v = c.u(1)?;
                let f = c.u(1)?;
                if f & 1 != 0 {
                    c.take(8)?;
                }
                let heap = c.u(self.r.offset_size)?;
                if !self.r.undefined(heap) {
                    return Err(bad("HDF5: dense link storage is not supported (more than eight links in a group of the newest format)"));
                }
            }
            let mut members = Vec::new();
            for (name, header) in links {
                self.names.entry(header as u64).or_insert_with(|| name.clone());
                members.push((name, self.load(header)?));
            }
            H5Object::Group(H5Group { attributes, members })
        } else if messages.iter().any(|m| m.kind == 0x08) {
            H5Object::Dataset(H5Dataset { attributes, data: read_data(&self.r, &messages)? })
        } else {
            H5Object::Group(H5Group { attributes, members: Vec::new() })
        };
        self.active.remove(&addr);
        self.objects.insert(addr as u64, object.clone());
        Ok(object)
    }
}

// ANCHOR: hdf5_decode
/// Parses an HDF5 file held in memory. The signature is searched for at offsets 0, 512, 1024, ...
/// (a user block, as in MATLAB v7.3 files, comes first).
pub fn hdf5_decode(bytes: &[u8]) -> Result<Hdf5File, ErrorsJSL> {
    const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
    let mut base = 0usize;
    while bytes.get(base..base + 8) != Some(SIGNATURE) {
        base = if base == 0 { 512 } else { base * 2 };
        if base + 8 > bytes.len() {
            return Err(bad("HDF5: signature not found"));
        }
    }
    let version = *bytes.get(base + 8).ok_or_else(|| bad("HDF5: truncated superblock"))?;
    let (offset_size, length_size, root_addr) = match version {
        0 | 1 => {
            let (o, l) = (bytes.get(base + 13).copied().unwrap_or(0) as usize, bytes.get(base + 14).copied().unwrap_or(0) as usize);
            if !(o == 8 || o == 4) || !(l == 8 || l == 4) {
                return Err(bad("HDF5: unsupported sizes of offsets and lengths"));
            }
            // After the fixed part (and, in version 1, the indexed storage K): the four addresses,
            // then the root group's symbol table entry.
            let start = base + 24 + if version == 1 { 4 } else { 0 };
            let entry = start + 4 * o;
            let r = Reader { b: bytes, base, offset_size: o, length_size: l };
            let header = r.offset(entry - base + o)?;
            (o, l, header)
        }
        2 | 3 => {
            let (o, l) = (bytes.get(base + 9).copied().unwrap_or(0) as usize, bytes.get(base + 10).copied().unwrap_or(0) as usize);
            if !(o == 8 || o == 4) || !(l == 8 || l == 4) {
                return Err(bad("HDF5: unsupported sizes of offsets and lengths"));
            }
            let r = Reader { b: bytes, base, offset_size: o, length_size: l };
            let root = r.offset(12 + 3 * o)?;
            (o, l, root)
        }
        _ => return Err(bad("HDF5: unsupported superblock version")),
    };
    let r = Reader { b: bytes, base, offset_size, length_size };
    let mut loader = Loader { r, objects: HashMap::new(), names: HashMap::new(), active: HashSet::new(), count: 0 };
    let root = match loader.load(root_addr as usize)? {
        H5Object::Group(g) => g,
        H5Object::Dataset(_) => return Err(bad("HDF5: the root is not a group")),
    };
    Ok(Hdf5File { root, objects: loader.objects, names: loader.names })
}
// ANCHOR_END: hdf5_decode

/// Reads an HDF5 file.
pub fn read_hdf5_file(path: impl AsRef<Path>) -> Result<Hdf5File, ErrorsJSL> {
    hdf5_decode(&std::fs::read(path).map_err(|_| ErrorsJSL::RuntimeError("could not read the HDF5 file"))?)
}

// ------------------------------------------------------------------------------ MATLAB v7.3

use crate::matlab::{MatClass, MatValue};

fn attr_string(o: &H5Object, name: &str) -> Option<String> {
    o.attribute(name)?.to_strings()?.into_iter().next()
}

fn attr_f64(o: &H5Object, name: &str) -> Option<f64> {
    o.attribute(name)?.to_f64()?.first().copied()
}

fn mat_class(name: &str) -> Option<MatClass> {
    Some(match name {
        "double" => MatClass::Double,
        "single" => MatClass::Single,
        "int8" => MatClass::Int8,
        "uint8" => MatClass::Uint8,
        "int16" => MatClass::Int16,
        "uint16" => MatClass::Uint16,
        "int32" => MatClass::Int32,
        "uint32" => MatClass::Uint32,
        "int64" => MatClass::Int64,
        "uint64" => MatClass::Uint64,
        _ => return None,
    })
}

/// The real and imaginary parts of a numeric dataset (complex values are compounds of `real` and
/// `imag`).
fn re_im(a: &H5Array) -> Result<(Vec<f64>, Option<Vec<f64>>), ErrorsJSL> {
    if let H5Type::Compound { .. } = a.dtype {
        let (mut re, mut im) = (Vec::with_capacity(a.values.len()), Vec::with_capacity(a.values.len()));
        for v in &a.values {
            let H5Value::Compound(m) = v else { return Err(bad("MAT-file (v7.3): bad complex element")) };
            let get = |n: &str| match m.iter().find(|(k, _)| k == n) {
                Some((_, H5Value::Float(f))) => Ok(*f),
                Some((_, H5Value::Int(i))) => Ok(*i as f64),
                Some((_, H5Value::UInt(u))) => Ok(*u as f64),
                _ => Err(bad("MAT-file (v7.3): bad complex element")),
            };
            re.push(get("real")?);
            im.push(get("imag")?);
        }
        Ok((re, Some(im)))
    } else {
        Ok((a.to_f64().ok_or_else(|| bad("MAT-file (v7.3): a numeric dataset of an unexpected type"))?, None))
    }
}

/// MATLAB's dimensions: HDF5 stores the transpose, so they are the dataset's reversed.
fn mat_dims(shape: &[usize]) -> Vec<usize> {
    let mut d: Vec<usize> = shape.iter().rev().copied().collect();
    if d.len() == 1 {
        d.push(1);
    }
    if d.is_empty() {
        d = vec![1, 1];
    }
    d
}

fn mat_convert(file: &Hdf5File, o: &H5Object, depth: usize) -> Result<MatValue, ErrorsJSL> {
    if depth > 64 {
        return Err(bad("MAT-file (v7.3): nesting too deep"));
    }
    let class = attr_string(o, "MATLAB_class").ok_or_else(|| bad("MAT-file (v7.3): an object without MATLAB_class"))?;
    match o {
        H5Object::Dataset(d) => {
            if attr_f64(o, "MATLAB_empty") == Some(1.0) {
                // The dataset holds the dimensions, in MATLAB's order.
                let dims: Vec<usize> = d.data.to_f64().unwrap_or_default().iter().map(|&x| x as usize).collect();
                return Ok(match class.as_str() {
                    "cell" => MatValue::Cell { dims, cells: Vec::new() },
                    "char" => MatValue::Char { dims, chars: Vec::new() },
                    "logical" => MatValue::Logical { dims, data: Vec::new() },
                    other => MatValue::Numeric { class: mat_class(other).ok_or_else(|| bad("MAT-file (v7.3): unsupported class"))?, dims, real: Vec::new(), imag: None },
                });
            }
            let dims = mat_dims(&d.data.shape);
            match class.as_str() {
                "char" => {
                    let chars = d.data.to_f64().ok_or_else(|| bad("MAT-file (v7.3): bad char data"))?.iter().map(|&c| char::from_u32(c as u32).unwrap_or('\u{fffd}')).collect();
                    Ok(MatValue::Char { dims, chars })
                }
                "logical" => Ok(MatValue::Logical { dims, data: d.data.to_f64().ok_or_else(|| bad("MAT-file (v7.3): bad logical data"))?.iter().map(|&x| x != 0.0).collect() }),
                "cell" => {
                    let mut cells = Vec::with_capacity(d.data.values.len());
                    for v in &d.data.values {
                        let H5Value::Reference(r) = v else { return Err(bad("MAT-file (v7.3): a cell element is not a reference")) };
                        let target = file.object_at(*r).ok_or_else(|| bad("MAT-file (v7.3): a dangling reference"))?;
                        cells.push(mat_convert(file, target, depth + 1)?);
                    }
                    Ok(MatValue::Cell { dims, cells })
                }
                other => {
                    let cls = mat_class(other).ok_or_else(|| bad("MAT-file (v7.3): unsupported class (function handles and objects are not read)"))?;
                    let (real, imag) = re_im(&d.data)?;
                    Ok(MatValue::Numeric { class: cls, dims, real, imag })
                }
            }
        }
        H5Object::Group(g) => {
            if let Some(nrows) = attr_f64(o, "MATLAB_sparse") {
                let field = |n: &str| match g.get(n) {
                    Some(H5Object::Dataset(d)) => Ok(&d.data),
                    _ => Err(bad("MAT-file (v7.3): a sparse matrix without data, ir or jc")),
                };
                let (real, imag) = re_im(field("data")?)?;
                let ir = field("ir")?.to_f64().unwrap_or_default().iter().map(|&x| x as usize).collect();
                let jc: Vec<usize> = field("jc")?.to_f64().unwrap_or_default().iter().map(|&x| x as usize).collect();
                return Ok(MatValue::Sparse { nrows: nrows as usize, ncols: jc.len().saturating_sub(1), row_indices: ir, col_ptr: jc, real, imag, logical: class == "logical" });
            }
            if class != "struct" {
                return Err(bad("MAT-file (v7.3): unsupported class (function handles and objects are not read)"));
            }
            // A scalar structure holds its values; a structure array holds, per field, a dataset of
            // references to the elements' values.
            let mut fields = Vec::new();
            let mut columns: Vec<Vec<MatValue>> = Vec::new();
            let mut dims = vec![1usize, 1];
            for (name, member) in &g.members {
                fields.push(name.clone());
                let is_array = matches!(member, H5Object::Dataset(d) if member.attribute("MATLAB_class").is_none() && d.data.dtype == H5Type::Reference);
                if is_array {
                    let H5Object::Dataset(d) = member else { unreachable!() };
                    dims = mat_dims(&d.data.shape);
                    let mut col = Vec::new();
                    for v in &d.data.values {
                        let H5Value::Reference(r) = v else { return Err(bad("MAT-file (v7.3): bad structure array field")) };
                        let target = file.object_at(*r).ok_or_else(|| bad("MAT-file (v7.3): a dangling reference"))?;
                        col.push(mat_convert(file, target, depth + 1)?);
                    }
                    columns.push(col);
                } else {
                    columns.push(vec![mat_convert(file, member, depth + 1)?]);
                }
            }
            let count = columns.first().map_or(1, Vec::len);
            let elements = (0..count).map(|i| columns.iter().map(|c| c[i].clone()).collect()).collect();
            Ok(MatValue::Struct { dims, fields, elements })
        }
    }
}

// ANCHOR: mat73_decode
/// Reads a MATLAB v7.3 MAT-file (an HDF5 file with a 512-byte user block): the variables in the
/// order the file lists them (alphabetical), as the values [`crate::mat_decode`] gives for level 5.
/// Numeric, logical and character arrays (empty ones too), complex arrays, sparse matrices, cell
/// arrays and structures (scalar and arrays) are read; function handles, objects and `table`s are
/// reported as errors. The order of a structure's fields is the file's (alphabetical), not
/// MATLAB's.
pub fn mat73_decode(bytes: &[u8]) -> Result<Vec<(String, MatValue)>, ErrorsJSL> {
    let file = hdf5_decode(bytes)?;
    let mut out = Vec::new();
    for (name, o) in &file.root.members {
        if name == "#refs#" || name == "#subsystem#" {
            continue;
        }
        out.push((name.clone(), mat_convert(&file, o, 0)?));
    }
    Ok(out)
}
// ANCHOR_END: mat73_decode

/// Reads a MATLAB v7.3 MAT-file.
pub fn read_mat73_file(path: impl AsRef<Path>) -> Result<Vec<(String, MatValue)>, ErrorsJSL> {
    mat73_decode(&std::fs::read(path).map_err(|_| ErrorsJSL::RuntimeError("could not read the MAT-file"))?)
}

// ------------------------------------------------------------------------------ NetCDF-4

use crate::netcdf::{NcValue, NcVariable, NetCdf};

fn nc_value(a: &H5Array) -> Result<NcValue, ErrorsJSL> {
    Ok(match &a.dtype {
        H5Type::FixedString { .. } | H5Type::VarString => NcValue::Char(a.to_strings().unwrap_or_default().join("")),
        H5Type::Int { size: 1, signed: true, .. } => NcValue::Byte(a.to_f64().unwrap_or_default().iter().map(|&x| x as i8).collect()),
        H5Type::Int { size: 2, signed: true, .. } => NcValue::Short(a.to_f64().unwrap_or_default().iter().map(|&x| x as i16).collect()),
        H5Type::Int { size: 4, signed: true, .. } => NcValue::Int(a.to_f64().unwrap_or_default().iter().map(|&x| x as i32).collect()),
        H5Type::Float { size: 4, .. } => NcValue::Float(a.to_f64().unwrap_or_default().iter().map(|&x| x as f32).collect()),
        H5Type::Int { .. } | H5Type::Float { .. } | H5Type::Enum { .. } => NcValue::Double(a.to_f64().ok_or_else(|| bad("NetCDF-4: bad numeric data"))?),
        _ => return Err(bad("NetCDF-4: unsupported datatype")),
    })
}

// ANCHOR: netcdf4_decode
/// Reads the root group of a NetCDF-4 file into the [`NetCdf`] of the classic model: dimensions
/// (the file's dimension scales), global attributes and variables with their attributes. Types
/// NetCDF-3 lacks (64-bit and unsigned integers, enumerations) are widened to `f64`; subgroups,
/// user-defined types and the unlimited-dimension flag are not represented, so every dimension
/// has its current length.
pub fn netcdf4_decode(bytes: &[u8]) -> Result<NetCdf, ErrorsJSL> {
    let file = hdf5_decode(bytes)?;
    const INTERNAL: [&str; 6] = ["CLASS", "NAME", "DIMENSION_LIST", "REFERENCE_LIST", "_Netcdf4Dimid", "_Netcdf4Coordinates"];
    let mut nc = NetCdf::new();
    nc.version = 4;
    // Dimension scales, in file order, by the address of their headers.
    let mut scale_names = HashSet::new();
    for (name, o) in &file.root.members {
        if let H5Object::Dataset(d) = o
            && attr_string(o, "CLASS").as_deref() == Some("DIMENSION_SCALE")
        {
            let placeholder = attr_string(o, "NAME").is_some_and(|n| n.starts_with("This is a netCDF dimension but not a netCDF variable"));
            let length = d.data.shape.first().copied().unwrap_or(1);
            nc.dimensions.push((name.clone(), Some(length)));
            if placeholder {
                scale_names.insert(name.clone());
            }
        }
    }
    for (name, a) in &file.root.attributes {
        if !INTERNAL.contains(&name.as_str()) && name != "_NCProperties" {
            nc.attributes.push((name.clone(), nc_value(a)?));
        }
    }
    for (name, o) in &file.root.members {
        let H5Object::Dataset(d) = o else { continue };
        if scale_names.contains(name) {
            continue;
        }
        let dims: Vec<usize> = match o.attribute("DIMENSION_LIST") {
            Some(list) => list
                .values
                .iter()
                .map(|v| match v {
                    H5Value::Sequence(s) => match s.first() {
                        Some(H5Value::Reference(r)) => file.name_of(*r).and_then(|n| nc.dimensions.iter().position(|(dn, _)| dn == n)).ok_or_else(|| bad("NetCDF-4: a dimension list names an unknown dimension")),
                        _ => Err(bad("NetCDF-4: an empty dimension list entry")),
                    },
                    _ => Err(bad("NetCDF-4: a malformed dimension list")),
                })
                .collect::<Result<_, _>>()?,
            None if attr_string(o, "CLASS").as_deref() == Some("DIMENSION_SCALE") => vec![nc.dimensions.iter().position(|(dn, _)| dn == name).unwrap_or(0)],
            None => Vec::new(),
        };
        let mut var = NcVariable::new(name, dims, nc_value(&d.data)?);
        for (an, a) in o.attributes() {
            if !INTERNAL.contains(&an.as_str()) {
                var.attributes.push((an.clone(), nc_value(a)?));
            }
        }
        nc.variables.push(var);
    }
    Ok(nc)
}
// ANCHOR_END: netcdf4_decode

/// Reads a NetCDF-4 file.
pub fn read_netcdf4_file(path: impl AsRef<Path>) -> Result<NetCdf, ErrorsJSL> {
    netcdf4_decode(&std::fs::read(path).map_err(|_| ErrorsJSL::RuntimeError("could not read the NetCDF-4 file"))?)
}
