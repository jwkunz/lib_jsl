//! NumPy `.npz` archives (`numpy.savez`, `numpy.savez_compressed` and `numpy.load`).
//!
//! An `.npz` file is a ZIP archive whose members are `.npy` files named `<name>.npy`. This module
//! reads and writes the ZIP container itself:
//!
//! - The reader finds the end-of-central-directory record, and reads each member's name, method,
//!   sizes, CRC-32 and offset from the *central directory*, not from the local headers, which may
//!   hold zeros when a data descriptor follows the data. ZIP64 (sizes and offsets above 4 GiB,
//!   or 65 535 members and more) is read. Members may be stored (method 0) or deflated (8); each
//!   is checked against its CRC-32 and its declared size.
//! - The writer stores (`savez`) or deflates (`savez_compressed`) each member, and uses ZIP64
//!   records exactly when a size or an offset needs them.
//! - Safety: encrypted members, other compression methods, path-traversal and duplicate names,
//!   truncated archives, size and CRC mismatches and decompression bombs are errors, never panics.
//!   Nothing is written to the file system by name.
//!
//! See the book entry [Data files](https://jwkunz.github.io/lib_jsl/book/foundations/data-files.html#numpy-npz).

use crate::deflate::{deflate, inflate_limited};
use crate::npy::{NpyArray, npy_decode, npy_encode};
use crate::png::crc32;
use lib_jsl_core::ErrorsJSL;
use std::collections::HashSet;
use std::path::Path;

fn bad(msg: &'static str) -> ErrorsJSL {
    ErrorsJSL::RuntimeError(msg)
}

const SIG_LOCAL: u32 = 0x0403_4b50;
const SIG_CENTRAL: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const SIG_EOCD64: u32 = 0x0606_4b50;
const SIG_LOCATOR64: u32 = 0x0706_4b50;
const U32_MAX: u64 = 0xFFFF_FFFF;
const U16_MAX: usize = 0xFFFF;

/// The largest member the reader will expand (a guard against decompression bombs).
const MAX_MEMBER: u64 = 1 << 36;

fn u16_at(b: &[u8], p: usize) -> Result<u16, ErrorsJSL> {
    b.get(p..p + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| bad("Truncated ZIP archive."))
}

fn u32_at(b: &[u8], p: usize) -> Result<u32, ErrorsJSL> {
    b.get(p..p + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| bad("Truncated ZIP archive."))
}

fn u64_at(b: &[u8], p: usize) -> Result<u64, ErrorsJSL> {
    b.get(p..p + 8).map(|s| u64::from_le_bytes(s.try_into().expect("8 bytes"))).ok_or_else(|| bad("Truncated ZIP archive."))
}

/// A member's name must stay inside the archive: not absolute, no `..` or drive component, no
/// backslashes or NULs.
fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('\0')
        && !name.contains('\\')
        && !name.starts_with('/')
        && !name.split('/').any(|c| c == ".." || (c.len() >= 2 && c.as_bytes()[1] == b':' && c.as_bytes()[0].is_ascii_alphabetic()))
}

#[derive(Clone, Debug)]
struct Entry {
    /// The name as stored, for example `arr_0.npy`.
    name: String,
    method: u16,
    crc: u32,
    compressed: u64,
    size: u64,
    offset: u64,
}

// ANCHOR: zip_read
/// A parsed `.npz` archive, borrowing its bytes. Members are decoded on demand.
#[derive(Clone, Debug)]
pub struct NpzArchive<'a> {
    bytes: &'a [u8],
    entries: Vec<Entry>,
}

impl<'a> NpzArchive<'a> {
    /// Reads the central directory of a ZIP archive, validating every member's name.
    pub fn new(bytes: &'a [u8]) -> Result<Self, ErrorsJSL> {
        let len = bytes.len();
        if len < 22 {
            return Err(bad("Not a ZIP archive."));
        }
        // The end-of-central-directory record: the last 22 + comment bytes.
        let eocd = (len.saturating_sub(22 + U16_MAX)..=len - 22)
            .rev()
            .find(|&i| u32_at(bytes, i).ok() == Some(SIG_EOCD) && u16_at(bytes, i + 20).ok().is_some_and(|c| i + 22 + c as usize == len))
            .ok_or_else(|| bad("Not a ZIP archive: no end-of-central-directory record."))?;
        let (disk, cd_disk) = (u16_at(bytes, eocd + 4)?, u16_at(bytes, eocd + 6)?);
        let mut total = u16_at(bytes, eocd + 10)? as u64;
        let mut cd_size = u32_at(bytes, eocd + 12)? as u64;
        let mut cd_offset = u32_at(bytes, eocd + 16)? as u64;
        if total == U16_MAX as u64 || cd_size == U32_MAX || cd_offset == U32_MAX {
            // ZIP64: the locator sits just before the end record and points at the ZIP64 record.
            let loc = eocd.checked_sub(20).filter(|&l| u32_at(bytes, l).ok() == Some(SIG_LOCATOR64));
            if let Some(loc) = loc {
                let z = usize::try_from(u64_at(bytes, loc + 8)?).map_err(|_| bad("ZIP64 offset out of range."))?;
                if u32_at(bytes, z)? != SIG_EOCD64 {
                    return Err(bad("Corrupt ZIP64 end-of-central-directory record."));
                }
                total = u64_at(bytes, z + 32)?;
                cd_size = u64_at(bytes, z + 40)?;
                cd_offset = u64_at(bytes, z + 48)?;
            }
        } else if disk != 0 || cd_disk != 0 {
            return Err(bad("Multi-volume ZIP archives are not supported."));
        }
        let cd_start = usize::try_from(cd_offset).map_err(|_| bad("ZIP offset out of range."))?;
        let cd_end = cd_offset.checked_add(cd_size).and_then(|e| usize::try_from(e).ok()).filter(|&e| e <= len).ok_or_else(|| bad("The central directory lies outside the archive."))?;
        if total > (cd_end.saturating_sub(cd_start) / 46) as u64 {
            return Err(bad("The central directory is smaller than its member count."));
        }
        let mut entries = Vec::with_capacity(total as usize);
        let mut seen = HashSet::new();
        let mut p = cd_start;
        for _ in 0..total {
            if u32_at(bytes, p)? != SIG_CENTRAL || p + 46 > cd_end {
                return Err(bad("Corrupt ZIP central directory."));
            }
            let flags = u16_at(bytes, p + 8)?;
            let method = u16_at(bytes, p + 10)?;
            let crc = u32_at(bytes, p + 16)?;
            let (mut compressed, mut size) = (u32_at(bytes, p + 20)? as u64, u32_at(bytes, p + 24)? as u64);
            let (nlen, elen, clen) = (u16_at(bytes, p + 28)? as usize, u16_at(bytes, p + 30)? as usize, u16_at(bytes, p + 32)? as usize);
            let mut offset = u32_at(bytes, p + 42)? as u64;
            let name_end = p + 46 + nlen;
            let extra_end = name_end + elen;
            if extra_end + clen > cd_end {
                return Err(bad("Corrupt ZIP central directory."));
            }
            // The ZIP64 extra field holds, in order, those of size, compressed size and offset
            // that are 0xFFFFFFFF in the fixed fields.
            let extra = &bytes[name_end..extra_end];
            let mut q = 0;
            while q + 4 <= extra.len() {
                let (id, sz) = (u16_at(extra, q)?, u16_at(extra, q + 2)? as usize);
                let body = extra.get(q + 4..q + 4 + sz).ok_or_else(|| bad("Corrupt ZIP extra field."))?;
                if id == 1 {
                    let mut r = 0;
                    for field in [&mut size, &mut compressed, &mut offset] {
                        if *field == U32_MAX {
                            *field = u64_at(body, r)?;
                            r += 8;
                        }
                    }
                }
                q += 4 + sz;
            }
            let raw = &bytes[p + 46..name_end];
            let name = if flags & 0x800 != 0 { std::str::from_utf8(raw).map_err(|_| bad("A ZIP member name is not valid UTF-8."))?.to_string() } else { raw.iter().map(|&c| c as char).collect() };
            p = extra_end + clen;
            if flags & 0x41 != 0 {
                return Err(bad("Encrypted ZIP members are not supported."));
            }
            if name.ends_with('/') {
                continue; // a directory entry
            }
            if !safe_name(&name) {
                return Err(bad("A ZIP member name would leave the archive (absolute path, `..`, backslash)."));
            }
            if !seen.insert(name.clone()) {
                return Err(bad("The ZIP archive has two members with the same name."));
            }
            entries.push(Entry { name, method, crc, compressed, size, offset });
        }
        Ok(NpzArchive { bytes, entries })
    }

    /// The member names, with `.npy` removed as `numpy.load` does.
    pub fn names(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.name.strip_suffix(".npy").unwrap_or(&e.name).to_string()).collect()
    }

    /// The number of members.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the archive has no members.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether a member of this name exists (with or without `.npy`).
    pub fn contains(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    fn find(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name || e.name.strip_suffix(".npy") == Some(name))
    }

    /// The bytes of a member, expanded and checked against its CRC-32 and size.
    pub fn raw(&self, name: &str) -> Result<Vec<u8>, ErrorsJSL> {
        let e = self.find(name).ok_or_else(|| bad("No such member in the archive."))?;
        let off = usize::try_from(e.offset).map_err(|_| bad("ZIP offset out of range."))?;
        if u32_at(self.bytes, off)? != SIG_LOCAL {
            return Err(bad("Corrupt ZIP local header."));
        }
        let (nlen, elen) = (u16_at(self.bytes, off + 26)? as usize, u16_at(self.bytes, off + 28)? as usize);
        let start = off + 30 + nlen + elen;
        let end = e.compressed.checked_add(start as u64).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| bad("ZIP size out of range."))?;
        let data = self.bytes.get(start..end).ok_or_else(|| bad("Truncated ZIP member."))?;
        if e.size > MAX_MEMBER {
            return Err(bad("A ZIP member is larger than the size limit."));
        }
        let out = match e.method {
            0 => {
                if e.compressed != e.size {
                    return Err(bad("A stored ZIP member's sizes disagree."));
                }
                data.to_vec()
            }
            8 => inflate_limited(data, e.size as usize)?,
            _ => return Err(bad("Unsupported ZIP compression method (only stored and deflate).")),
        };
        if out.len() as u64 != e.size {
            return Err(bad("A ZIP member's size differs from its directory entry."));
        }
        if crc32(&[&out]) != e.crc {
            return Err(bad("ZIP member CRC-32 mismatch."));
        }
        Ok(out)
    }

    /// The array stored in a member (the name with or without `.npy`).
    pub fn get(&self, name: &str) -> Result<NpyArray, ErrorsJSL> {
        npy_decode(&self.raw(name)?)
    }
}
// ANCHOR_END: zip_read

/// Reads every `.npy` member of an `.npz` archive, as `(name, array)` pairs in archive order with
/// `.npy` removed from the names. Members of other names are skipped.
pub fn npz_decode(bytes: &[u8]) -> Result<Vec<(String, NpyArray)>, ErrorsJSL> {
    let archive = NpzArchive::new(bytes)?;
    archive.entries.iter().filter(|e| e.name.ends_with(".npy")).map(|e| Ok((e.name.trim_end_matches(".npy").to_string(), archive.get(&e.name)?))).collect()
}

fn valid_member_name(name: &str) -> bool {
    safe_name(name) && !name.contains('/') && !name.ends_with(".npy")
}

struct Member {
    name: String,
    crc: u32,
    method: u16,
    data: Vec<u8>,
    size: u64,
}

fn write_zip(members: &[(String, Vec<u8>)], compressed: bool, force_zip64: bool) -> Result<Vec<u8>, ErrorsJSL> {
    let parts: Vec<Member> = members
        .iter()
        .map(|(name, raw)| {
            let data = if compressed { deflate(raw, 6) } else { raw.clone() };
            Member { name: name.clone(), crc: crc32(&[raw]), method: if compressed { 8 } else { 0 }, data, size: raw.len() as u64 }
        })
        .collect();
    let mut out: Vec<u8> = Vec::new();
    let mut offsets = Vec::with_capacity(parts.len());
    let mut big = Vec::with_capacity(parts.len());
    for m in &parts {
        offsets.push(out.len() as u64);
        let zip64 = force_zip64 || m.size >= U32_MAX || m.data.len() as u64 >= U32_MAX;
        big.push(zip64);
        let flags: u16 = if m.name.is_ascii() { 0 } else { 0x800 };
        out.extend(SIG_LOCAL.to_le_bytes());
        out.extend((if zip64 { 45u16 } else if compressed { 20 } else { 10 }).to_le_bytes());
        out.extend(flags.to_le_bytes());
        out.extend(m.method.to_le_bytes());
        out.extend(0u16.to_le_bytes()); // time
        out.extend(0x21u16.to_le_bytes()); // date: 1980-01-01
        out.extend(m.crc.to_le_bytes());
        if zip64 {
            out.extend((U32_MAX as u32).to_le_bytes());
            out.extend((U32_MAX as u32).to_le_bytes());
        } else {
            out.extend((m.data.len() as u32).to_le_bytes());
            out.extend((m.size as u32).to_le_bytes());
        }
        out.extend((m.name.len() as u16).to_le_bytes());
        out.extend((if zip64 { 20u16 } else { 0 }).to_le_bytes());
        out.extend(m.name.as_bytes());
        if zip64 {
            out.extend(1u16.to_le_bytes());
            out.extend(16u16.to_le_bytes());
            out.extend(m.size.to_le_bytes());
            out.extend((m.data.len() as u64).to_le_bytes());
        }
        out.extend(&m.data);
    }
    let cd_start = out.len() as u64;
    for (i, m) in parts.iter().enumerate() {
        let off_big = force_zip64 || offsets[i] >= U32_MAX;
        let flags: u16 = if m.name.is_ascii() { 0 } else { 0x800 };
        // The ZIP64 extra field holds, in order, those of size, compressed size and offset that
        // are written as 0xFFFFFFFF in the fixed fields.
        let mut extra = Vec::new();
        let (size32, comp32) = if big[i] { (U32_MAX as u32, U32_MAX as u32) } else { (m.size as u32, m.data.len() as u32) };
        if big[i] {
            extra.extend(m.size.to_le_bytes());
            extra.extend((m.data.len() as u64).to_le_bytes());
        }
        if off_big {
            extra.extend(offsets[i].to_le_bytes());
        }
        let needed: u16 = if big[i] || off_big { 45 } else if compressed { 20 } else { 10 };
        out.extend(SIG_CENTRAL.to_le_bytes());
        out.extend(needed.max(20).to_le_bytes()); // version made by
        out.extend(needed.to_le_bytes());
        out.extend(flags.to_le_bytes());
        out.extend(m.method.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend(0x21u16.to_le_bytes());
        out.extend(m.crc.to_le_bytes());
        out.extend(comp32.to_le_bytes());
        out.extend(size32.to_le_bytes());
        out.extend((m.name.len() as u16).to_le_bytes());
        out.extend((if extra.is_empty() { 0u16 } else { extra.len() as u16 + 4 }).to_le_bytes());
        out.extend(0u16.to_le_bytes()); // comment
        out.extend(0u16.to_le_bytes()); // disk
        out.extend(0u16.to_le_bytes()); // internal attributes
        out.extend(0u32.to_le_bytes()); // external attributes
        out.extend((if off_big { U32_MAX as u32 } else { offsets[i] as u32 }).to_le_bytes());
        out.extend(m.name.as_bytes());
        if !extra.is_empty() {
            out.extend(1u16.to_le_bytes());
            out.extend((extra.len() as u16).to_le_bytes());
            out.extend(&extra);
        }
    }
    let cd_size = out.len() as u64 - cd_start;
    let n = parts.len();
    let zip64_end = force_zip64 || n >= U16_MAX || cd_start >= U32_MAX || cd_size >= U32_MAX;
    if zip64_end {
        let z = out.len() as u64;
        out.extend(SIG_EOCD64.to_le_bytes());
        out.extend(44u64.to_le_bytes());
        out.extend(45u16.to_le_bytes());
        out.extend(45u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend((n as u64).to_le_bytes());
        out.extend((n as u64).to_le_bytes());
        out.extend(cd_size.to_le_bytes());
        out.extend(cd_start.to_le_bytes());
        out.extend(SIG_LOCATOR64.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(z.to_le_bytes());
        out.extend(1u32.to_le_bytes());
    }
    out.extend(SIG_EOCD.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((n.min(U16_MAX) as u16).to_le_bytes());
    out.extend((n.min(U16_MAX) as u16).to_le_bytes());
    out.extend((if zip64_end { U32_MAX as u32 } else { cd_size as u32 }).to_le_bytes());
    out.extend((if zip64_end { U32_MAX as u32 } else { cd_start as u32 }).to_le_bytes());
    out.extend(0u16.to_le_bytes());
    Ok(out)
}

fn encode(arrays: &[(&str, &NpyArray)], compressed: bool, force_zip64: bool) -> Result<Vec<u8>, ErrorsJSL> {
    let mut seen = HashSet::new();
    let mut members = Vec::with_capacity(arrays.len());
    for (name, array) in arrays {
        if !valid_member_name(name) {
            return Err(ErrorsJSL::InvalidInputRange("An .npz member name must be non-empty, without `/`, `\\`, `..` or a trailing `.npy`."));
        }
        if !seen.insert(*name) {
            return Err(ErrorsJSL::InvalidInputRange("Two .npz members have the same name."));
        }
        members.push((format!("{name}.npy"), npy_encode(array)?));
    }
    write_zip(&members, compressed, force_zip64)
}

// ANCHOR: savez
/// Builds an `.npz` archive from named arrays (`numpy.savez`, or `numpy.savez_compressed` when
/// `compressed`): each array becomes the member `<name>.npy`. Names must be non-empty, distinct,
/// and free of `/`, `\`, `..` and a trailing `.npy`. Sizes and offsets that do not fit 32 bits get
/// ZIP64 records.
pub fn npz_encode(arrays: &[(&str, &NpyArray)], compressed: bool) -> Result<Vec<u8>, ErrorsJSL> {
    encode(arrays, compressed, false)
}
// ANCHOR_END: savez

/// As [`npz_encode`], for arrays without names: they are called `arr_0`, `arr_1`, ... as
/// `numpy.savez` does.
pub fn npz_encode_positional(arrays: &[&NpyArray], compressed: bool) -> Result<Vec<u8>, ErrorsJSL> {
    let names: Vec<String> = (0..arrays.len()).map(|i| format!("arr_{i}")).collect();
    let named: Vec<(&str, &NpyArray)> = names.iter().map(String::as_str).zip(arrays.iter().copied()).collect();
    npz_encode(&named, compressed)
}

/// As [`npz_encode`], with ZIP64 records on every member and on the end of the directory even
/// though the sizes do not need them (what NumPy's `savez` does for the local headers). Mainly
/// for testing readers.
pub fn npz_encode_zip64(arrays: &[(&str, &NpyArray)], compressed: bool) -> Result<Vec<u8>, ErrorsJSL> {
    encode(arrays, compressed, true)
}

/// Reads an `.npz` file.
pub fn read_npz_file(path: impl AsRef<Path>) -> Result<Vec<(String, NpyArray)>, ErrorsJSL> {
    npz_decode(&std::fs::read(path).map_err(|_| bad("Could not read the .npz file."))?)
}

/// Writes an `.npz` file.
pub fn write_npz_file(path: impl AsRef<Path>, arrays: &[(&str, &NpyArray)], compressed: bool) -> Result<(), ErrorsJSL> {
    std::fs::write(path, npz_encode(arrays, compressed)?).map_err(|_| bad("Could not write the .npz file."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npy::NpyData;
    use num_complex::Complex;

    fn sample() -> Vec<(String, NpyArray)> {
        vec![
            ("a".into(), NpyArray::new(vec![2, 3], NpyData::F64(vec![-2.0, -0.5, 1.0, 2.5, 4.0, 5.5])).unwrap()),
            ("b".into(), NpyArray::new(vec![4], NpyData::I16(vec![1, -2, 300, -400])).unwrap()),
            ("flags".into(), NpyArray::new(vec![3], NpyData::Bool(vec![true, false, true])).unwrap()),
            ("z".into(), NpyArray::new(vec![2], NpyData::C128(vec![Complex::new(1.0, 2.0), Complex::new(0.0, -0.5)])).unwrap()),
            ("scalar".into(), NpyArray::new(vec![], NpyData::U8(vec![7])).unwrap()),
            ("empty".into(), NpyArray::new(vec![0, 4], NpyData::F32(vec![])).unwrap()),
            ("big".into(), NpyArray::new(vec![5000], NpyData::F64((0..5000).map(|i| (i % 17) as f64).collect())).unwrap()),
        ]
    }

    fn refs(v: &[(String, NpyArray)]) -> Vec<(&str, &NpyArray)> {
        v.iter().map(|(n, a)| (n.as_str(), a)).collect()
    }

    #[test]
    fn round_trips_stored_compressed_and_zip64() {
        let arrays = sample();
        for (compressed, zip64) in [(false, false), (true, false), (false, true), (true, true)] {
            let bytes = if zip64 { npz_encode_zip64(&refs(&arrays), compressed) } else { npz_encode(&refs(&arrays), compressed) }.unwrap();
            let back = npz_decode(&bytes).unwrap();
            assert_eq!(back, arrays, "compressed = {compressed}, zip64 = {zip64}");
            let archive = NpzArchive::new(&bytes).unwrap();
            assert_eq!(archive.len(), 7);
            assert!(archive.contains("a") && archive.contains("a.npy") && !archive.contains("q"));
            assert_eq!(archive.get("b").unwrap(), arrays[1].1);
            assert!(archive.get("missing").is_err());
        }
        let stored = npz_encode(&refs(&arrays), false).unwrap();
        let deflated = npz_encode(&refs(&arrays), true).unwrap();
        assert!(deflated.len() < stored.len() - 20000, "the compressible array shrinks: {} vs {}", deflated.len(), stored.len());
    }

    #[test]
    fn positional_names_follow_numpy() {
        let a = &sample()[0].1;
        let b = &sample()[1].1;
        let bytes = npz_encode_positional(&[a, b], false).unwrap();
        let names: Vec<String> = npz_decode(&bytes).unwrap().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["arr_0", "arr_1"]);
    }

    #[test]
    fn empty_archive_and_name_rules() {
        let bytes = npz_encode(&[], false).unwrap();
        assert!(NpzArchive::new(&bytes).unwrap().is_empty());
        let a = &sample()[0].1;
        for bad_name in ["", "a/b", "..", "x\\y", "has.npy", "nul\0"] {
            assert!(npz_encode(&[(bad_name, a)], false).is_err(), "{bad_name:?}");
        }
        assert!(npz_encode(&[("a", a), ("a", a)], false).is_err());
        assert!(npz_encode(&[("tëst", a)], false).is_ok());
        assert_eq!(npz_decode(&npz_encode(&[("tëst", a)], true).unwrap()).unwrap()[0].0, "tëst");
    }

    fn raw_zip(names: &[&str]) -> Vec<u8> {
        let a = npy_encode(&sample()[1].1).unwrap();
        write_zip(&names.iter().map(|n| (n.to_string(), a.clone())).collect::<Vec<_>>(), false, false).unwrap()
    }

    #[test]
    fn dangerous_names_are_refused() {
        for name in ["../evil.npy", "/etc/passwd.npy", "a/../../b.npy", "c:/x.npy", "back\\slash.npy"] {
            assert!(NpzArchive::new(&raw_zip(&[name])).is_err(), "{name}");
        }
        assert!(NpzArchive::new(&raw_zip(&["a.npy", "a.npy"])).is_err(), "duplicate names");
        assert!(NpzArchive::new(&raw_zip(&["dir/inner.npy"])).is_ok());
    }

    #[test]
    fn damage_is_detected() {
        let arrays = sample();
        let stored = npz_encode(&refs(&arrays[..2]), false).unwrap();
        // Truncation anywhere fails (the end record is gone, or a member is cut).
        for cut in 0..stored.len() - 1 {
            let r = npz_decode(&stored[..cut]);
            assert!(r.is_err(), "cut at {cut}");
        }
        // A flipped data byte fails the CRC.
        let mut flipped = stored.clone();
        let data_at = 30 + "a.npy".len() + 150;
        flipped[data_at] ^= 0x10;
        assert!(npz_decode(&flipped).is_err());
        // The same for a compressed member.
        let deflated = npz_encode(&refs(&arrays[..2]), true).unwrap();
        let mut d = deflated.clone();
        d[30 + "a.npy".len() + 20] ^= 0x04;
        assert!(npz_decode(&d).is_err());
        // Encrypted, and an unsupported method (bzip2 = 12).
        let find_central = |b: &[u8]| (0..b.len() - 4).find(|&i| b[i..i + 4] == SIG_CENTRAL.to_le_bytes()).unwrap();
        let mut enc = stored.clone();
        let c = find_central(&enc);
        enc[c + 8] |= 1;
        assert!(NpzArchive::new(&enc).is_err());
        let mut bz = stored.clone();
        bz[c + 10] = 12;
        assert!(NpzArchive::new(&bz).unwrap().raw("a").is_err());
        // A member declared smaller than it expands: the size limit stops the inflation.
        let mut small = deflated.clone();
        let c = find_central(&small);
        small[c + 24..c + 28].copy_from_slice(&3u32.to_le_bytes());
        assert!(NpzArchive::new(&small).unwrap().raw("a").is_err());
    }

    #[test]
    fn corrupt_bytes_never_panic() {
        let arrays = sample();
        for compressed in [false, true] {
            let bytes = npz_encode(&refs(&arrays[..3]), compressed).unwrap();
            let mut state = 5u64;
            for _ in 0..2000 {
                let mut b = bytes.clone();
                for _ in 0..1 + state % 3 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let i = (state >> 33) as usize % b.len();
                    b[i] = (state >> 20) as u8;
                }
                let _ = npz_decode(&b);
            }
        }
    }
}
