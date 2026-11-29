//! A level-4 MAT-file written by SciPy (`savemat(..., format="4")`; see
//! `book/generator/data/make_io_refs.py`): the library reads it, and writing what it read gives
//! back the same bytes.

use lib_jsl_file_io::matlab::{MatClass, MatValue};
use lib_jsl_file_io::matlab4::{MatVersion, mat4_decode, mat4_encode, mat_version};

#[test]
fn scipys_level4_file_reads_and_rewrites_identically() {
    let bytes = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/scipy_v4.mat")).unwrap();
    assert_eq!(mat_version(&bytes).unwrap(), MatVersion::V4);
    let vars = mat4_decode(&bytes).unwrap();
    let names: Vec<&str> = vars.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "z", "i16", "f32", "s", "sp", "spz"]);
    assert!(matches!(&vars[0].1, MatValue::Numeric { class: MatClass::Double, dims, .. } if dims == &vec![4, 5]));
    assert!(matches!(&vars[1].1, MatValue::Numeric { real, imag: Some(im), .. } if real == &vec![1.0, 3.0] && im == &vec![-2.0, 0.5]));
    assert!(matches!(&vars[2].1, MatValue::Numeric { class: MatClass::Int16, real, .. } if real == &vec![-7.0, 300.0]));
    assert!(matches!(&vars[3].1, MatValue::Numeric { class: MatClass::Single, real, .. } if real == &vec![0.5, -1.25]));
    assert_eq!(vars[4].1.as_string().as_deref(), Some("hello world"));
    assert!(matches!(&vars[5].1, MatValue::Sparse { nrows: 12, ncols: 12, imag: None, .. }));
    assert!(matches!(&vars[6].1, MatValue::Sparse { nrows: 6, ncols: 6, imag: Some(_), .. }));
    assert_eq!(mat4_encode(&vars).unwrap(), bytes, "the library's writer produces SciPy's bytes");
}
