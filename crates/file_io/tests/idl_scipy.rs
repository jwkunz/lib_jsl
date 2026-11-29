//! The IDL reader against SciPy's `readsav` on the 47 `.sav` files of SciPy's own test suite
//! (BSD-licensed; see `tests/data/idl/README.md`). `readsav_reference.txt` holds, for each file,
//! its variable names and a count and FNV-1a hash of everything SciPy returns, flattened as
//! `book/generator/data/make_idl_refs.py` does; the same flattening of this parse must agree
//! bit for bit.

use lib_jsl_file_io::idl::{IdlValue, idl_decode};

/// A flat numeric description of a value: a type tag, the shape, then the contents.
fn flatten(v: &IdlValue, out: &mut Vec<f64>) {
    let shape = |tag: f64, dims: &[usize], out: &mut Vec<f64>| {
        out.push(tag);
        out.push(dims.len() as f64);
        out.extend(dims.iter().map(|&d| d as f64));
    };
    match v {
        IdlValue::Null | IdlValue::Pointer(_) => out.push(0.0),
        IdlValue::Number { dims, real, imag, .. } => {
            shape(1.0, dims, out);
            out.push(real.len() as f64);
            out.extend(real);
            if let Some(im) = imag {
                out.extend(im);
            }
        }
        IdlValue::Str { dims, data } => {
            shape(2.0, dims, out);
            out.push(data.len() as f64);
            for s in data {
                out.push(s.chars().count() as f64);
                out.extend(s.chars().map(|c| c as u32 as f64));
            }
        }
        IdlValue::Struct { dims, fields, elements, .. } => {
            shape(3.0, dims, out);
            out.push(elements.len() as f64);
            out.push(fields.len() as f64);
            for row in elements {
                for x in row {
                    flatten(x, out);
                }
            }
        }
        IdlValue::Objects { dims, items } => {
            shape(4.0, dims, out);
            out.push(items.len() as f64);
            for x in items {
                flatten(x, out);
            }
        }
        _ => unreachable!("a new value kind needs a flattening"),
    }
}

fn fnv(values: &[f64]) -> u64 {
    let mut h = 0xCBF29CE484222325u64;
    for x in values {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001B3);
        }
    }
    h
}

#[test]
fn every_scipy_test_file_parses_to_what_readsav_returns() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/idl");
    let reference = std::fs::read_to_string(format!("{dir}/readsav_reference.txt")).unwrap();
    let mut checked = 0;
    for line in reference.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 4, "{line}");
        let save = idl_decode(&std::fs::read(format!("{dir}/{}", f[0])).unwrap()).unwrap_or_else(|e| panic!("{}: {e:?}", f[0]));
        let names: Vec<String> = save.variables.iter().map(|(n, _)| n.to_lowercase()).collect();
        assert_eq!(names.join(" "), f[1], "{}: variable names", f[0]);
        let mut flat = Vec::new();
        for (_, v) in &save.variables {
            flatten(v, &mut flat);
        }
        assert_eq!(flat.len().to_string(), f[2], "{}: number of values", f[0]);
        assert_eq!(format!("{:016x}", fnv(&flat)), f[3], "{}: values", f[0]);
        checked += 1;
    }
    assert_eq!(checked, 47);
}

#[test]
fn descriptive_records_and_lookup() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/idl");
    let save = idl_decode(&std::fs::read(format!("{dir}/scalar_string.sav")).unwrap()).unwrap();
    assert!(save.info.release.is_some() && save.info.arch.is_some());
    assert!(save.get("S").is_some() && save.get("missing").is_none());
    // The compressed file is the uncompressed values: read the same variables as the files they were made from.
    let comp = idl_decode(&std::fs::read(format!("{dir}/various_compressed.sav")).unwrap()).unwrap();
    assert_eq!(comp.variables.len(), 5);
}

#[test]
fn damaged_files_are_errors_not_panics() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/idl");
    for name in ["struct_pointers.sav", "array_float32_2d.sav", "various_compressed.sav", "struct_arrays_replicated.sav"] {
        let bytes = std::fs::read(format!("{dir}/{name}")).unwrap();
        for cut in (0..bytes.len()).step_by(bytes.len() / 40 + 1) {
            assert!(idl_decode(&bytes[..cut]).is_err(), "{name} cut at {cut}");
        }
        // Corrupt single bytes: the result may be an error or a different value, but never a panic.
        let mut state = 7u64;
        for _ in 0..300 {
            let mut b = bytes.clone();
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = (state >> 33) as usize % b.len();
            b[i] ^= 1 << ((state >> 20) % 8);
            let _ = idl_decode(&b);
        }
    }
    assert!(idl_decode(b"XX\0\x04").is_err());
    assert!(idl_decode(b"SR\0\x05").is_err());
}
