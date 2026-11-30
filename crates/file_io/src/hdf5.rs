//! A reader for HDF5 files (the format under MATLAB v7.3 `.mat` files and NetCDF-4 `.nc` files):
//! groups, datasets, attributes and their data, without the HDF5 library.
//!
//! Supported: superblock versions 0 to 3 (and a user block, as MATLAB writes); object headers of
//! version 1 and 2 with continuation blocks; groups by symbol table (version 1 B-tree and local
//! heap) or by link messages; datasets with compact, contiguous or chunked storage (the version 1
//! B-tree chunk index and the single-chunk, implicit, fixed-array, extensible-array and version 2
//! B-tree indexes of layout versions 4 and 5) and the deflate, shuffle, Fletcher-32 and LZF filters;
//! fixed-point, floating-point, string, bitfield, enumeration, compound, array, reference and
//! variable-length datatypes (also those committed to the file); fill values; attributes in the object
//! header, and dense link and attribute storage (a fractal heap indexed by a version 2 B-tree, which
//! groups of the newest format switch to beyond eight links or attributes). Not supported (reported as
//! errors): external and virtual storage, the shared message heap, the other filters, and writing.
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
    /// A fixed-size array (row-major) of the base type, as a compound member or a dataset's element.
    Array { dims: Vec<usize>, base: Box<H5Type> },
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
            H5Type::Array { dims, base } => dims.iter().product::<usize>() * base.size(),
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
    /// The maximum shape the dataset was created with, `None` in a position for an unlimited
    /// dimension (empty if the file does not record it).
    pub max_shape: Vec<Option<usize>>,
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

/// The body of a shared message (flag bit 1): committed datatypes and the like are stored in another
/// object's header, whose message of the same kind is the body. Messages in the shared message heap
/// (files with a shared object header message table) are not read.
fn resolve_shared(r: &Reader, kind: u16, body: &[u8]) -> Result<Vec<u8>, ErrorsJSL> {
    let mut c = Cur { b: body, p: 0 };
    let version = c.u(1)?;
    let ty = c.u(1)?;
    let addr = match version {
        1 => {
            c.take(6)?;
            c.u(r.offset_size)?
        }
        2 => c.u(r.offset_size)?,
        3 if ty == 2 => c.u(r.offset_size)?,
        3 if ty == 3 => return Ok(c.take(body.len() - 2)?.to_vec()),
        _ => return Err(bad("HDF5: messages in the shared message heap are not supported")),
    };
    let target = read_messages(r, addr as usize)?;
    target.into_iter().find(|m| m.kind == kind).map(|m| m.data).ok_or_else(|| bad("HDF5: a shared message whose object has no message of that kind"))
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
                let msg_flags = data[q + 3];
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
                } else if msg_flags & 2 != 0 {
                    out.push(Message { kind, data: resolve_shared(r, kind, body)? });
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
                let msg_flags = data[q + 4];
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
                    let data = if msg_flags & 2 != 0 { resolve_shared(r, kind, body)? } else { body.to_vec() };
                    out.push(Message { kind, data });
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
        10 => {
            // Array: version 2 has reserved bytes and permutation indices, version 3 does not.
            let nd = c.u(1)? as usize;
            if version < 3 {
                c.take(3)?;
            }
            let dims = (0..nd).map(|_| c.u(4).map(|v| v as usize)).collect::<Result<Vec<_>, _>>()?;
            if version < 3 {
                c.take(4 * nd)?;
            }
            let base = parse_datatype(c)?;
            if dims.iter().product::<usize>().checked_mul(base.size()) != Some(size) {
                return Err(bad("HDF5: an array datatype whose size does not match its dimensions"));
            }
            H5Type::Array { dims, base: Box::new(base) }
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

/// The maximum dimensions of a dataspace (`None` for an unlimited one), if it records them.
fn dataspace_max(data: &[u8], r: &Reader) -> Option<Vec<Option<usize>>> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u(1).ok()?;
    let rank = c.u(1).ok()? as usize;
    let flags = c.u(1).ok()?;
    if version >= 2 {
        c.u(1).ok()?;
    } else {
        c.take(1).ok()?;
    }
    if version == 1 {
        c.take(4).ok()?;
    }
    if flags & 1 == 0 {
        return None;
    }
    c.take(rank * r.length_size).ok()?;
    let unlimited = if r.length_size == 8 { u64::MAX } else { u32::MAX as u64 };
    (0..rank).map(|_| c.u(r.length_size).ok().map(|v| if v == unlimited { None } else { Some(v as usize) })).collect()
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
        H5Type::Array { dims, base } => {
            let w = base.size();
            let count = dims.iter().product::<usize>();
            if raw.len() < count * w {
                return Err(bad("HDF5: an array element shorter than its type"));
            }
            H5Value::Sequence((0..count).map(|i| decode_element(&raw[i * w..(i + 1) * w], base, r)).collect::<Result<_, _>>()?)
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
    /// Layout version 4: the chunk index is one of several kinds (`index`: 1 single chunk, 2
    /// implicit, 3 fixed array, 4 extensible array, 5 version 2 B-tree).
    ChunkedV4 { index: u8, flags: u8, chunk: Vec<usize>, addr: u64, single: Option<(usize, u32)>, page_bits: u8 },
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
        // Version 5 (HDF5 2.0, for chunks over 4 GiB) is version 4 with wider dimension sizes, which the
        // encoded size field already covers.
        4 | 5 => {
            let class = c.u(1)?;
            match class {
                0 => {
                    let n = c.u(2)? as usize;
                    Ok(Layout::Compact(c.take(n)?.to_vec()))
                }
                1 => Ok(Layout::Contiguous { addr: c.u(r.offset_size)?, size: c.u(r.length_size)? }),
                2 => {
                    let flags = c.u(1)? as u8;
                    let dim = c.u(1)? as usize;
                    let enc = c.u(1)? as usize;
                    let chunk = (0..dim).map(|_| c.u(enc).map(|v| v as usize)).collect::<Result<Vec<_>, _>>()?;
                    let index = c.u(1)? as u8;
                    let (mut single, mut page_bits) = (None, 0u8);
                    match index {
                        1 if flags & 2 != 0 => single = Some((c.u(r.length_size)? as usize, c.u(4)? as u32)),
                        3 => page_bits = c.u(1)? as u8,
                        4 => {
                            c.take(5)?;
                        }
                        5 => {
                            c.take(6)?;
                        }
                        _ => {}
                    }
                    Ok(Layout::ChunkedV4 { index, flags, chunk, addr: c.u(r.offset_size)?, single, page_bits })
                }
                3 => Err(bad("HDF5: virtual datasets are not supported")),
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
        _ => Err(bad("HDF5: unsupported data layout version (versions 1 to 5 are read)")),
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
            32000 => {
                // LZF (h5py's own filter); the third client value is the size of the uncompressed chunk.
                let out_len = f.values.get(2).copied().map(|v| v as usize).ok_or_else(|| bad("HDF5: an LZF filter without the chunk size"))?;
                bytes = lzf_decompress(&bytes, out_len)?;
            }
            4 => return Err(bad("HDF5: the SZIP filter is not supported")),
            5 => return Err(bad("HDF5: the N-bit filter is not supported")),
            6 => return Err(bad("HDF5: the scale-offset filter is not supported")),
            _ => return Err(bad("HDF5: unsupported filter (deflate, shuffle, Fletcher-32 and LZF are read)")),
        }
    }
    Ok(bytes)
}

/// liblzf's decompressor: control bytes below 32 start a run of `ctrl + 1` literal bytes, the others a
/// back-reference of length `(ctrl >> 5) + 2` (plus a byte if the length field is 7) at a distance
/// of `((ctrl & 31) << 8) + next byte + 1`, which may overlap its own output.
fn lzf_decompress(input: &[u8], out_len: usize) -> Result<Vec<u8>, ErrorsJSL> {
    let corrupt = || bad("HDF5: a corrupt LZF chunk");
    let mut out: Vec<u8> = Vec::with_capacity(out_len);
    let mut i = 0;
    while i < input.len() {
        let ctrl = input[i] as usize;
        i += 1;
        if ctrl < 32 {
            let run = ctrl + 1;
            let lit = input.get(i..i + run).ok_or_else(corrupt)?;
            out.extend_from_slice(lit);
            i += run;
        } else {
            let mut len = ctrl >> 5;
            if len == 7 {
                len += *input.get(i).ok_or_else(corrupt)? as usize;
                i += 1;
            }
            let dist = ((ctrl & 0x1f) << 8) + *input.get(i).ok_or_else(corrupt)? as usize + 1;
            i += 1;
            len += 2;
            if dist > out.len() {
                return Err(corrupt());
            }
            let start = out.len() - dist;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
        if out.len() > out_len {
            return Err(corrupt());
        }
    }
    if out.len() != out_len {
        return Err(corrupt());
    }
    Ok(out)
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

/// Copies chunks into an array of `total` bytes (clipping at the edges): `(offsets, address, size, mask)`.
#[allow(clippy::too_many_arguments)]
fn copy_chunks(r: &Reader, shape: &[usize], chunk: &[usize], list: &[Chunk], filters: &[Filter], es: usize, total: usize, fill: Option<&[u8]>) -> Result<Vec<u8>, ErrorsJSL> {
    let rank = shape.len();
    let mut out = filled(total, es, fill);
    let chunk_dims = &chunk[..rank];
    let chunk_elems: usize = chunk_dims.iter().product();
    for (offsets, addr, size, mask) in list {
        let bytes = unfilter(r.slice(*addr, *size)?.to_vec(), filters, *mask, es)?;
        if bytes.len() < chunk_elems * es {
            return Err(bad("HDF5: a chunk is smaller than its shape"));
        }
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
    Ok(out)
}

/// A buffer of `total` bytes holding the dataset's fill value in every element (zeros without one).
fn filled(total: usize, es: usize, fill: Option<&[u8]>) -> Vec<u8> {
    match fill {
        Some(f) if f.len() == es && es > 0 && f.iter().any(|&b| b != 0) => f.iter().copied().cycle().take(total).collect(),
        _ => vec![0u8; total],
    }
}

/// The fill value of a dataset from its fill value message (the new one, type 5, or the old one, type 4),
/// if one is defined.
fn parse_fill_value(messages: &[Message]) -> Option<Vec<u8>> {
    let find = |k: u16| messages.iter().find(|m| m.kind == k);
    let size_and_value = |c: &mut Cur| -> Option<Vec<u8>> {
        let size = c.u(4).ok()? as usize;
        if size == 0 { None } else { c.take(size).ok().map(|b| b.to_vec()) }
    };
    if let Some(m) = find(0x05) {
        let mut c = Cur { b: &m.data, p: 0 };
        match c.u(1).ok()? {
            1 | 2 => {
                c.take(2).ok()?;
                if c.u(1).ok()? == 0 {
                    return None;
                }
                size_and_value(&mut c)
            }
            3 => {
                let flags = c.u(1).ok()?;
                if flags & 0x20 == 0 { None } else { size_and_value(&mut c) }
            }
            _ => None,
        }
    } else {
        find(0x04).and_then(|m| size_and_value(&mut Cur { b: &m.data, p: 0 }))
    }
}

/// The chunks of a dataset of layout version 4, for the chunk index kinds that are read: a single
/// chunk, implicit addresses, a fixed array (paged or not), or a version 2 B-tree.
#[allow(clippy::too_many_arguments)]
fn chunk_list_v4(r: &Reader, shape: &[usize], max_dims: Option<&[Option<usize>]>, chunk: &[usize], index: u8, flags: u8, addr: usize, single: Option<(usize, u32)>, page_bits: u8, es: usize, filtered: bool) -> Result<Vec<Chunk>, ErrorsJSL> {
    let rank = shape.len();
    let chunk_bytes = chunk[..rank].iter().product::<usize>() * es;
    let grid: Vec<usize> = (0..rank).map(|d| shape[d].div_ceil(chunk[d])).collect();
    let ncells: usize = grid.iter().product();
    let coords = |lin: usize| -> Vec<usize> {
        let mut rest = lin;
        let mut c = vec![0usize; rank + 1];
        for d in (0..rank).rev() {
            c[d] = (rest % grid[d]) * chunk[d];
            rest /= grid[d];
        }
        c
    };
    let mut out = Vec::new();
    match index {
        1 => {
            let (size, mask) = single.unwrap_or((chunk_bytes, 0));
            out.push((vec![0; rank + 1], addr, size, mask));
        }
        2 => {
            for i in 0..ncells {
                out.push((coords(i), addr + i * chunk_bytes, chunk_bytes, 0));
            }
        }
        3 => {
            if r.slice(addr, 4)? != b"FAHD" {
                return Err(bad("HDF5: bad fixed array header"));
            }
            let elem_size = r.uint(addr + 6, 1)? as usize;
            let nelem = r.uint(addr + 8, r.length_size)? as usize;
            let block = r.offset(addr + 8 + r.length_size)? as usize;
            if r.slice(block, 4)? != b"FADB" {
                return Err(bad("HDF5: bad fixed array data block"));
            }
            let page_elems = 1usize << page_bits.min(40);
            // Elements are in the block itself, or in consecutive pages after its prefix (a page
            // bitmap, then each page with its own checksum).
            let (first, page_stride) = if nelem > page_elems {
                let npages = nelem.div_ceil(page_elems);
                (block + 6 + r.offset_size + npages.div_ceil(8) + 4, Some(page_elems * elem_size + 4))
            } else {
                (block + 6 + r.offset_size, None)
            };
            let valid = |a: u64| !r.undefined(a) && a != 0 && (a as usize) < r.b.len();
            for i in 0..nelem.min(ncells) {
                let p = match page_stride {
                    Some(stride) => first + (i / page_elems) * stride + (i % page_elems) * elem_size,
                    None => first + i * elem_size,
                };
                let a = r.offset(p)?;
                if valid(a) {
                    if filtered {
                        let nb = elem_size.checked_sub(r.offset_size + 4).ok_or_else(|| bad("HDF5: bad fixed array element size"))?;
                        out.push((coords(i), a as usize, r.uint(p + r.offset_size, nb)? as usize, r.uint(p + r.offset_size + nb, 4)? as u32));
                    } else {
                        out.push((coords(i), a as usize, chunk_bytes, 0));
                    }
                }
            }
        }
        5 => {
            let _ = flags;
            for rec in btree2_records(r, addr)? {
                let o = r.offset_size;
                let a = le(&rec[..o]);
                let (size, mask, at) = if filtered {
                    let nb = rec.len() - o - 4 - 8 * rank;
                    (le(&rec[o..o + nb]) as usize, le(&rec[o + nb..o + nb + 4]) as u32, o + nb + 4)
                } else {
                    (chunk_bytes, 0, o)
                };
                let mut offsets: Vec<usize> = (0..rank).map(|d| le(&rec[at + 8 * d..at + 8 * d + 8]) as usize * chunk[d]).collect();
                offsets.push(0);
                out.push((offsets, a as usize, size, mask));
            }
        }
        4 => extensible_array_chunks(r, addr, shape, max_dims, chunk, &grid, es, filtered, &mut out)?,
        _ => return Err(bad("HDF5: unsupported chunk index kind")),
    }
    Ok(out)
}

/// The chunks of an extensible array index: a header, an index block holding the first elements and the
/// addresses of the first data blocks, then super blocks that point to data blocks of doubling sizes
/// (paged when large). The element of a chunk is found from its linear index, which runs over the
/// chunk grid with the (single) unlimited dimension slowest, so that the array can grow.
#[allow(clippy::too_many_arguments)]
fn extensible_array_chunks(r: &Reader, hd: usize, shape: &[usize], max_dims: Option<&[Option<usize>]>, chunk: &[usize], grid: &[usize], es: usize, filtered: bool, out: &mut Vec<Chunk>) -> Result<(), ErrorsJSL> {
    let _ = es;
    let rank = shape.len();
    if r.slice(hd, 4)? != b"EAHD" {
        return Err(bad("HDF5: bad extensible array header"));
    }
    let o = r.offset_size;
    let elem_size = r.uint(hd + 6, 1)? as usize;
    let max_bits = r.uint(hd + 7, 1)? as usize;
    let idx_elmts = r.uint(hd + 8, 1)? as usize;
    let dblk_min = r.uint(hd + 9, 1)? as usize;
    let sblk_min_ptrs = r.uint(hd + 10, 1)? as usize;
    let page_bits = r.uint(hd + 11, 1)? as usize;
    let ib = r.offset(hd + 12 + 6 * r.length_size)?;
    if dblk_min == 0 || !dblk_min.is_power_of_two() || !sblk_min_ptrs.is_power_of_two() || max_bits == 0 || max_bits > 63 || page_bits > 40 || elem_size < o {
        return Err(bad("HDF5: bad extensible array parameters"));
    }
    let log2 = |v: usize| v.trailing_zeros() as usize;
    let nsblks = 1 + max_bits.saturating_sub(log2(dblk_min));
    let ib_nsblks = 2 * log2(sblk_min_ptrs);
    let ib_ndblks = 2 * (sblk_min_ptrs - 1);
    let arr_off = max_bits.div_ceil(8);
    let page_elems = 1usize << page_bits;
    let nb = elem_size.checked_sub(o + 4);
    // The unlimited dimension is the slowest; the others count chunks over their maximum extent.
    let unlimited = max_dims.and_then(|m| m.iter().position(|d| d.is_none()));
    let counts: Vec<usize> = (0..rank).map(|d| match max_dims.and_then(|m| m.get(d)).copied().flatten() {
        Some(m) => m.div_ceil(chunk[d]).max(1),
        None => grid[d].max(1),
    }).collect();
    let order: Vec<usize> = match unlimited {
        Some(u) => std::iter::once(u).chain((0..rank).filter(|&d| d != u)).collect(),
        None => (0..rank).collect(),
    };
    let mut down = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        down[order[k]] = down[order[k + 1]] * counts[order[k + 1]];
    }
    let valid = |a: u64| !r.undefined(a) && (a as usize) < r.b.len();
    // The element of a chunk, given where it is stored.
    let element = |p: usize| -> Result<Option<(usize, usize, u32)>, ErrorsJSL> {
        let a = r.offset(p)?;
        if !valid(a) {
            return Ok(None);
        }
        if filtered {
            let nb = nb.ok_or_else(|| bad("HDF5: bad extensible array element size"))?;
            Ok(Some((a as usize, r.uint(p + o, nb)? as usize, r.uint(p + o + nb, 4)? as u32)))
        } else {
            Ok(Some((a as usize, usize::MAX, 0)))
        }
    };
    let chunk_bytes = chunk[..rank].iter().product::<usize>() * es;
    let ncells: usize = grid.iter().product();
    let has_index_block = !r.undefined(ib) && (ib as usize) < r.b.len();
    if has_index_block && r.slice(ib as usize, 4)? != b"EAIB" {
        return Err(bad("HDF5: bad extensible array index block"));
    }
    for cell in 0..ncells {
        // The chunk's coordinates in the grid (row-major over the current extent), and its element index.
        let mut rest = cell;
        let mut scaled = vec![0usize; rank];
        for d in (0..rank).rev() {
            scaled[d] = rest % grid[d];
            rest /= grid[d];
        }
        let idx: usize = (0..rank).map(|d| scaled[d] * down[d]).sum();
        let found = if !has_index_block {
            None
        } else if idx < idx_elmts {
            element(ib as usize + 6 + o + idx * elem_size)?
        } else {
            let k = idx - idx_elmts;
            let sblk = ((k / dblk_min) + 1).ilog2() as usize;
            if sblk >= nsblks {
                return Err(bad("HDF5: extensible array index out of range"));
            }
            let in_sblk = k - ((1usize << sblk) - 1) * dblk_min;
            let dblk_elems = dblk_min << sblk.div_ceil(2);
            let (dblk_idx, off) = (in_sblk / dblk_elems, in_sblk % dblk_elems);
            let ib_elems_end = ib as usize + 6 + o + idx_elmts * elem_size;
            let dblk_addr = if sblk < ib_nsblks {
                // Data blocks of the first super blocks are addressed from the index block.
                let first: usize = (0..sblk).map(|j| 1usize << (j / 2)).sum();
                r.offset(ib_elems_end + (first + dblk_idx) * o)?
            } else {
                let sb_addr = r.offset(ib_elems_end + ib_ndblks * o + (sblk - ib_nsblks) * o)?;
                if !valid(sb_addr) {
                    u64::MAX
                } else {
                    let sb = sb_addr as usize;
                    if r.slice(sb, 4)? != b"EASB" {
                        return Err(bad("HDF5: bad extensible array super block"));
                    }
                    let ndblks = 1usize << (sblk / 2);
                    let paged = dblk_elems > page_elems;
                    let npages = if paged { dblk_elems / page_elems } else { 0 };
                    let bitmap = npages.div_ceil(8);
                    let addrs = sb + 6 + o + arr_off + ndblks * bitmap;
                    r.offset(addrs + dblk_idx * o)?
                }
            };
            if !valid(dblk_addr) {
                None
            } else {
                let db = dblk_addr as usize;
                if r.slice(db, 4)? != b"EADB" {
                    return Err(bad("HDF5: bad extensible array data block"));
                }
                let prefix = 6 + o + arr_off;
                if dblk_elems > page_elems {
                    let (page, in_page) = (off / page_elems, off % page_elems);
                    // Pages follow the prefix and its checksum, each with a checksum of its own.
                    let at = db + prefix + 4 + page * (page_elems * elem_size + 4) + in_page * elem_size;
                    element(at)?
                } else {
                    element(db + prefix + off * elem_size)?
                }
            }
        };
        if let Some((a, size, mask)) = found {
            let coords: Vec<usize> = (0..rank).map(|d| scaled[d] * chunk[d]).chain(std::iter::once(0)).collect();
            out.push((coords, a, if size == usize::MAX { chunk_bytes } else { size }, mask));
        }
    }
    Ok(())
}

/// The elements of a dataset.
fn read_data(r: &Reader, messages: &[Message]) -> Result<H5Array, ErrorsJSL> {
    let find = |k: u16| messages.iter().find(|m| m.kind == k);
    let space = find(0x01).ok_or_else(|| bad("HDF5: a dataset without a dataspace"))?;
    let shape = parse_dataspace(&space.data, r)?;
    let dtype_msg = find(0x03).ok_or_else(|| bad("HDF5: a dataset without a datatype"))?;
    let dtype = parse_datatype(&mut Cur { b: &dtype_msg.data, p: 0 })?;
    if find(0x07).is_some() {
        return Err(bad("HDF5: datasets in external files are not supported"));
    }
    let layout = parse_layout(&find(0x08).ok_or_else(|| bad("HDF5: a dataset without a layout"))?.data, r)?;
    let max_dims = dataspace_max(&space.data, r);
    let fill = parse_fill_value(messages);
    let filters = match find(0x0b) {
        Some(m) => parse_filters(&m.data)?,
        None => Vec::new(),
    };
    let n: usize = shape.iter().product();
    let es = dtype.size();
    let total = n.checked_mul(es).filter(|&t| t <= 1 << 32).ok_or_else(|| bad("HDF5: dataset too large to read into memory (over 4 GiB)"))?;
    let raw: Vec<u8> = match layout {
        Layout::Compact(d) => d,
        Layout::Contiguous { addr, size } => {
            if r.undefined(addr) || n == 0 {
                filled(total, es, fill.as_deref())
            } else {
                r.slice(addr as usize, (size as usize).min(total).max(total))?.to_vec()
            }
        }
        Layout::Chunked { btree, chunk } => {
            let list = if !r.undefined(btree) && n > 0 { chunk_index(r, btree, shape.len() + 1)? } else { Vec::new() };
            copy_chunks(r, &shape, &chunk, &list, &filters, es, total, fill.as_deref())?
        }
        Layout::ChunkedV4 { index, flags, chunk, addr, single, page_bits } => {
            let list = if !r.undefined(addr) && n > 0 { chunk_list_v4(r, &shape, max_dims.as_deref(), &chunk, index, flags, addr as usize, single, page_bits, es, !filters.is_empty())? } else { Vec::new() };
            copy_chunks(r, &shape, &chunk, &list, &filters, es, total, fill.as_deref())?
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

// ------------------------------------------------------------------ dense storage (fractal heap)

/// `⌊log₂ x⌋`.
fn log2_floor(x: usize) -> usize {
    (usize::BITS - 1 - x.max(1).leading_zeros()) as usize
}

/// The number of bytes that HDF5 uses to encode a value up to `max`.
fn enc_size(max: usize) -> usize {
    (log2_floor(max) + 8) / 8
}

/// A fractal heap, reduced to what reading managed objects needs: the direct blocks, by the offset
/// in the heap's address space at which each starts.
struct FractalHeap {
    offset_bytes: usize,
    length_bytes: usize,
    /// (heap offset of the block, file address, size)
    blocks: Vec<(usize, usize, usize)>,
}

fn read_fractal_heap(r: &Reader, addr: usize) -> Result<FractalHeap, ErrorsJSL> {
    if r.slice(addr, 4)? != b"FRHP" {
        return Err(bad("HDF5: bad fractal heap header"));
    }
    let (o, l) = (r.offset_size, r.length_size);
    let mut c = Cur { b: r.slice(addr, 4 + 1 + 2 + 2 + 1 + 4 + 12 * l + 3 * o + 64)?, p: 5 };
    let _id_len = c.u(2)?;
    let filter_len = c.u(2)? as usize;
    let _flags = c.u(1)?;
    let max_managed = c.u(4)? as usize;
    c.take(l + o + l + o + 3 * l)?; // next huge id, huge B-tree, free space, free-space manager, managed space, allocated space, iterator offset
    let _managed_objects = c.u(l)?;
    c.take(4 * l)?; // huge objects (size, count), tiny objects (size, count)
    let width = c.u(2)? as usize;
    let start_size = c.u(l)? as usize;
    let max_direct = c.u(l)? as usize;
    let max_heap_bits = c.u(2)? as usize;
    let _start_rows = c.u(2)?;
    let root = c.u(o)?;
    let root_rows = c.u(2)? as usize;
    if filter_len > 0 {
        return Err(bad("HDF5: filtered fractal heaps are not supported"));
    }
    let offset_bytes = max_heap_bits.div_ceil(8);
    let length_bytes = enc_size(max_direct.min(max_managed));
    let mut blocks = Vec::new();
    if !r.undefined(root) {
        if root_rows == 0 {
            blocks.push((0, root as usize, start_size));
        } else {
            let first_row_bits = log2_floor(start_size) + log2_floor(width);
            let max_direct_rows = log2_floor(max_direct) - log2_floor(start_size) + 2;
            #[allow(clippy::too_many_arguments)]
            fn walk(r: &Reader, addr: usize, rows: usize, base: usize, width: usize, start_size: usize, max_direct_rows: usize, first_row_bits: usize, offset_bytes: usize, blocks: &mut Vec<(usize, usize, usize)>, depth: usize) -> Result<(), ErrorsJSL> {
                if depth > 16 || r.slice(addr, 4)? != b"FHIB" {
                    return Err(bad("HDF5: bad fractal heap indirect block"));
                }
                let mut p = addr + 4 + 1 + r.offset_size + offset_bytes;
                let mut offset = base;
                for row in 0..rows {
                    let size = if row == 0 { start_size } else { start_size << (row - 1) };
                    for _ in 0..width {
                        let child = r.offset(p)?;
                        p += r.offset_size;
                        if !r.undefined(child) {
                            if row < max_direct_rows {
                                blocks.push((offset, child as usize, size));
                            } else {
                                let child_rows = log2_floor(size) - first_row_bits + 1;
                                walk(r, child as usize, child_rows, offset, width, start_size, max_direct_rows, first_row_bits, offset_bytes, blocks, depth + 1)?;
                            }
                        }
                        offset += size;
                    }
                }
                Ok(())
            }
            walk(r, root as usize, root_rows, 0, width, start_size, max_direct_rows, first_row_bits, offset_bytes, &mut blocks, 0)?;
        }
    }
    blocks.sort_unstable();
    Ok(FractalHeap { offset_bytes, length_bytes, blocks })
}

impl FractalHeap {
    /// The bytes of the managed object a heap ID names.
    fn object(&self, r: &Reader, id: &[u8]) -> Result<Vec<u8>, ErrorsJSL> {
        if id.is_empty() || (id[0] >> 4) & 3 != 0 {
            return Err(bad("HDF5: only managed fractal-heap objects are supported"));
        }
        let off = le(id.get(1..1 + self.offset_bytes).ok_or_else(|| bad("HDF5: short heap ID"))?) as usize;
        let len = le(id.get(1 + self.offset_bytes..1 + self.offset_bytes + self.length_bytes).ok_or_else(|| bad("HDF5: short heap ID"))?) as usize;
        let k = self.blocks.partition_point(|b| b.0 <= off).checked_sub(1).ok_or_else(|| bad("HDF5: a heap object outside every block"))?;
        let (start, addr, size) = self.blocks[k];
        if off + len > start + size {
            return Err(bad("HDF5: a heap object crosses its block"));
        }
        Ok(r.slice(addr + (off - start), len)?.to_vec())
    }
}

/// The records of a version 2 B-tree (all of its leaves, in order).
fn btree2_records(r: &Reader, addr: usize) -> Result<Vec<Vec<u8>>, ErrorsJSL> {
    if r.slice(addr, 4)? != b"BTHD" {
        return Err(bad("HDF5: bad version 2 B-tree header"));
    }
    let (node_size, rec_size, depth) = (r.uint(addr + 6, 4)? as usize, r.uint(addr + 10, 2)? as usize, r.uint(addr + 12, 2)? as usize);
    let root = r.offset(addr + 16)? as usize;
    let root_n = r.uint(addr + 16 + r.offset_size, 2)? as usize;
    if root_n == 0 || r.undefined(root as u64) {
        return Ok(Vec::new());
    }
    // Sizes of the record counts in child pointers, from the maximum counts per level.
    let max_leaf = (node_size - 10) / rec_size;
    let nrec_bytes = enc_size(max_leaf);
    let mut max_nrec = vec![max_leaf];
    let mut cum = vec![max_leaf];
    for d in 1..=depth {
        let ptr = r.offset_size + nrec_bytes + if d > 1 { enc_size(cum[d - 1]) } else { 0 };
        let m = (node_size - 10 - ptr) / (rec_size + ptr);
        max_nrec.push(m);
        cum.push((m + 1) * cum[d - 1] + m);
    }
    #[allow(clippy::too_many_arguments)]
    fn node(r: &Reader, addr: usize, n: usize, depth: usize, rec_size: usize, nrec_bytes: usize, cum: &[usize], out: &mut Vec<Vec<u8>>) -> Result<(), ErrorsJSL> {
        let sig = r.slice(addr, 4)?;
        let recs = addr + 6;
        if depth == 0 {
            if sig != b"BTLF" {
                return Err(bad("HDF5: bad B-tree leaf"));
            }
            for k in 0..n {
                out.push(r.slice(recs + k * rec_size, rec_size)?.to_vec());
            }
            return Ok(());
        }
        if sig != b"BTIN" {
            return Err(bad("HDF5: bad B-tree internal node"));
        }
        let total_bytes = if depth > 1 { enc_size(cum[depth - 1]) } else { 0 };
        let ptr = r.offset_size + nrec_bytes + total_bytes;
        let ptrs = recs + n * rec_size;
        for k in 0..=n {
            let p = ptrs + k * ptr;
            let child = r.offset(p)? as usize;
            let cn = r.uint(p + r.offset_size, nrec_bytes)? as usize;
            node(r, child, cn, depth - 1, rec_size, nrec_bytes, cum, out)?;
            if k < n {
                out.push(r.slice(recs + k * rec_size, rec_size)?.to_vec());
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    node(r, root, root_n, depth, rec_size, nrec_bytes, &cum, &mut out)?;
    Ok(out)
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
        if let Some(m) = messages.iter().find(|m| m.kind == 0x15) {
            // Attribute info: dense storage when the fractal heap address is defined.
            let mut c = Cur { b: &m.data, p: 0 };
            let _v = c.u(1)?;
            let f = c.u(1)?;
            if f & 1 != 0 {
                c.take(2)?;
            }
            let (heap, index) = (c.u(self.r.offset_size)?, c.u(self.r.offset_size)?);
            if !self.r.undefined(heap) && !self.r.undefined(index) {
                let fh = read_fractal_heap(&self.r, heap as usize)?;
                for rec in btree2_records(&self.r, index as usize)? {
                    // Attribute name index records: heap ID (8 bytes), flags, creation order, hash.
                    let body = fh.object(&self.r, &rec[..8.min(rec.len())])?;
                    attributes.push(read_attribute(&body, &self.r)?);
                }
                attributes.sort_by(|x, y| x.0.cmp(&y.0));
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
                // Link info: dense link storage when the fractal heap address is defined.
                let mut c = Cur { b: &m.data, p: 0 };
                let _v = c.u(1)?;
                let f = c.u(1)?;
                if f & 1 != 0 {
                    c.take(8)?;
                }
                let (heap, index) = (c.u(self.r.offset_size)?, c.u(self.r.offset_size)?);
                if !self.r.undefined(heap) && !self.r.undefined(index) {
                    let fh = read_fractal_heap(&self.r, heap as usize)?;
                    let mut dense = Vec::new();
                    for rec in btree2_records(&self.r, index as usize)? {
                        // Link name index records: hash (4 bytes) and the heap ID.
                        let body = fh.object(&self.r, rec.get(4..).ok_or_else(|| bad("HDF5: short link record"))?)?;
                        if let Some(l) = parse_link(&body, &self.r)? {
                            dense.push(l);
                        }
                    }
                    dense.sort_by(|x, y| x.0.cmp(&y.0));
                    links.extend(dense);
                }
            }
            let mut members = Vec::new();
            for (name, header) in links {
                self.names.entry(header as u64).or_insert_with(|| name.clone());
                members.push((name, self.load(header)?));
            }
            H5Object::Group(H5Group { attributes, members })
        } else if messages.iter().any(|m| m.kind == 0x08) {
            {
                let max_shape = messages.iter().find(|m| m.kind == 0x01).and_then(|m| dataspace_max(&m.data, &self.r)).unwrap_or_default();
                H5Object::Dataset(H5Dataset { attributes, data: read_data(&self.r, &messages)?, max_shape })
            }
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
            // MATLAB's own order of the fields is in the attribute MATLAB_fields (names as
            // sequences of character codes); the file's members are alphabetical.
            let mut ordered: Vec<(&String, &H5Object)> = g.members.iter().map(|(n, m)| (n, m)).collect();
            if let Some(attr) = o.attribute("MATLAB_fields") {
                let names: Vec<String> = attr
                    .values
                    .iter()
                    .filter_map(|v| match v {
                        H5Value::Sequence(codes) => Some(
                            codes
                                .iter()
                                .map(|c| match c {
                                    // MATLAB stores the name as characters (1-byte strings, as in
                                    // files written by MATLAB) or as character codes.
                                    H5Value::Str(t) => t.clone(),
                                    H5Value::UInt(u) => char::from_u32(*u as u32).map(String::from).unwrap_or_default(),
                                    H5Value::Int(i) => char::from_u32(*i as u32).map(String::from).unwrap_or_default(),
                                    _ => String::new(),
                                })
                                .collect::<String>(),
                        ),
                        _ => None,
                    })
                    .collect();
                ordered.sort_by_key(|(n, _)| names.iter().position(|x| x == *n).unwrap_or(usize::MAX));
            }
            for (name, member) in ordered {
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
/// reported as errors. The order of a structure's fields is MATLAB's (the attribute
/// `MATLAB_fields`) when the file has it, and the file's (alphabetical) otherwise.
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
/// NetCDF-3 lacks (64-bit and unsigned integers, enumerations) are widened to `f64`; subgroups and
/// user-defined types are not represented (variables in subgroups are listed under the path
/// `group/name`). An unlimited dimension has length `None`, and `numrecs` is its current length.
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
            let unlimited = d.max_shape.first() == Some(&None);
            if unlimited {
                nc.numrecs = nc.numrecs.max(length);
            }
            nc.dimensions.push((name.clone(), if unlimited { None } else { Some(length) }));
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
    let mut flat: Vec<(String, &H5Object)> = Vec::new();
    fn collect<'a>(g: &'a H5Group, prefix: &str, out: &mut Vec<(String, &'a H5Object)>) {
        for (name, o) in &g.members {
            match o {
                H5Object::Dataset(_) => out.push((format!("{prefix}{name}"), o)),
                H5Object::Group(sub) => collect(sub, &format!("{prefix}{name}/"), out),
            }
        }
    }
    collect(&file.root, "", &mut flat);
    for (name, o) in &flat {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_version_5_is_version_4_with_wider_dimension_sizes() {
        let r = Reader { b: &[], base: 0, offset_size: 8, length_size: 8 };
        // From a file written by HDF5 2.0: one 2^33-element chunk (five bytes per dimension), single-chunk index.
        let msg = [5u8, 2, 0, 2, 5, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 1, 255, 255, 255, 255, 255, 255, 255, 255];
        match parse_layout(&msg, &r).unwrap() {
            Layout::ChunkedV4 { index, chunk, addr, .. } => {
                assert_eq!((index, chunk), (1, vec![1usize << 33, 1]));
                assert_eq!(addr, u64::MAX);
            }
            other => panic!("{other:?}"),
        }
        // Version 6 does not exist.
        let mut bad = msg;
        bad[0] = 6;
        assert!(parse_layout(&bad, &r).is_err());
    }

    #[test]
    fn lzf_literals_back_references_and_corrupt_input() {
        assert_eq!(lzf_decompress(&[2, b'a', b'b', b'c'], 3).unwrap(), b"abc");
        // A literal 'a', then a copy of length 3 at distance 1 (the source overlaps the output).
        assert_eq!(lzf_decompress(&[0, b'a', 0x20, 0], 4).unwrap(), b"aaaa");
        // A copy before the start, a literal run past the input, and the wrong output length.
        assert!(lzf_decompress(&[0x20, 5], 3).is_err());
        assert!(lzf_decompress(&[5, b'a'], 6).is_err());
        assert!(lzf_decompress(&[0, b'a'], 2).is_err());
    }
}
