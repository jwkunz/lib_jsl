//! `.npz` archives written by NumPy 2.x and by Python's `zipfile` (with data descriptors), read by
//! the library. `reference.txt`, from `book/generator/data/make_npz_refs.py`, holds for each
//! member the FNV-1a hash of the bytes `np.save` writes for it after conversion to little-endian
//! C order; the library's re-encoding of what it read must hash the same. The archives are also
//! rewritten by the library and read again.

use lib_jsl_file_io::npy::{NpyData, npy_encode};
use lib_jsl_file_io::npz::{NpzArchive, npz_decode, npz_encode, npz_encode_zip64};

fn fnv(data: &[u8]) -> String {
    let mut h = 0xCBF29CE484222325u64;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100000001B3);
    }
    format!("{h:016x}")
}

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/npz");

#[test]
fn every_member_reads_to_what_numpy_wrote() {
    let reference = std::fs::read_to_string(format!("{DIR}/reference.txt")).unwrap();
    let mut seen = 0;
    for file in ["numpy_savez_positional.npz", "numpy_savez_named.npz", "numpy_savez_compressed.npz", "python_descriptors.npz", "numpy_exotic.npz"] {
        let bytes = std::fs::read(format!("{DIR}/{file}")).unwrap();
        let archive = NpzArchive::new(&bytes).unwrap_or_else(|e| panic!("{file}: {e:?}"));
        let members = npz_decode(&bytes).unwrap_or_else(|e| panic!("{file}: {e:?}"));
        assert_eq!(members.len(), archive.len());
        for (name, array) in &members {
            let want = reference.lines().map(|l| l.split('\t').collect::<Vec<_>>()).find(|f| f[0] == file && f[1] == name).unwrap_or_else(|| panic!("{file}/{name} not in the reference"));
            assert_eq!(fnv(&npy_encode(array).unwrap()), want[2], "{file}/{name}");
            seen += 1;
        }
        // Rewriting what was read (stored, deflated, with ZIP64 records) reads back the same.
        let named: Vec<(&str, &_)> = members.iter().map(|(n, a)| (n.as_str(), a)).collect();
        for (compressed, zip64) in [(false, false), (true, false), (false, true)] {
            let out = if zip64 { npz_encode_zip64(&named, compressed) } else { npz_encode(&named, compressed) }.unwrap();
            assert_eq!(npz_decode(&out).unwrap(), members, "{file}: compressed = {compressed}, zip64 = {zip64}");
        }
    }
    assert_eq!(seen, reference.lines().count());
}

#[test]
fn numpy_values_are_what_was_saved() {
    let bytes = std::fs::read(format!("{DIR}/numpy_exotic.npz")).unwrap();
    let archive = NpzArchive::new(&bytes).unwrap();
    assert_eq!(archive.get("be_i4").unwrap().data, NpyData::I32(vec![1, -2, 70000]));
    // Fortran order is returned in C order: [[0, 1, 2], [3, 4, 5]].
    let f = archive.get("fortran").unwrap();
    assert_eq!((f.shape.clone(), f.data.clone()), (vec![2, 3], NpyData::F64(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])));
    assert_eq!(archive.get("half").unwrap().data, NpyData::F32(vec![0.5, -1.25, 65504.0, 2.0f32.powi(-14)]));
    let named = std::fs::read(format!("{DIR}/numpy_savez_named.npz")).unwrap();
    let a = NpzArchive::new(&named).unwrap();
    assert_eq!(a.names(), ["f8", "i2", "flags", "cplx", "scalar", "ramp"]);
    assert_eq!(a.get("scalar").unwrap().shape, Vec::<usize>::new());
}
