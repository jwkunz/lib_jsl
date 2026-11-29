//! The HDF5 reader against files written by h5py and netCDF4.
use lib_jsl_file_io::{H5Object, H5Value, hdf5_decode};

fn load(name: &str) -> lib_jsl_file_io::Hdf5File {
    let p = format!("{}/tests/data/hdf5/{name}", env!("CARGO_MANIFEST_DIR"));
    hdf5_decode(&std::fs::read(p).unwrap()).unwrap()
}

fn ds<'a>(f: &'a lib_jsl_file_io::Hdf5File, path: &str) -> &'a lib_jsl_file_io::H5Array {
    match f.root.path(path).unwrap_or_else(|| panic!("missing {path}")) {
        H5Object::Dataset(d) => &d.data,
        _ => panic!("not a dataset"),
    }
}

#[test]
fn basic_file() {
    let f = load("basic.h5");
    let a = ds(&f, "a");
    assert_eq!(a.shape, vec![3, 4]);
    assert_eq!(a.to_f64().unwrap(), (0..12).map(|v| v as f64).collect::<Vec<_>>());
    let c = ds(&f, "chunked");
    assert_eq!(c.shape, vec![100, 100]);
    assert_eq!(c.to_f64().unwrap(), (0..10000).map(|v| v as f64).collect::<Vec<_>>());
    assert_eq!(ds(&f, "big_endian").to_f64().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(ds(&f, "scalar").to_f64().unwrap(), vec![2.5]);
    assert_eq!(ds(&f, "text").to_strings().unwrap(), ["alpha", "beta", "gamma"]);
    assert_eq!(ds(&f, "vlen").to_strings().unwrap(), ["one", "twenty-two", "three hundred"]);
    assert_eq!(ds(&f, "group/uints").to_f64().unwrap(), vec![1.0, 2.0, 255.0]);
    assert_eq!(ds(&f, "empty").values.len(), 0);
    let cx = ds(&f, "complex");
    match &cx.values[1] {
        H5Value::Compound(m) => assert_eq!(m, &vec![("re".to_string(), H5Value::Float(2.0)), ("im".to_string(), H5Value::Float(0.0))]),
        v => panic!("{v:?}"),
    }
    let title = f.root.attributes.iter().find(|(n, _)| n == "title").unwrap();
    assert_eq!(title.1.to_strings().unwrap(), ["basic test"]);
    let ver = f.root.attributes.iter().find(|(n, _)| n == "version").unwrap();
    assert_eq!(ver.1.to_f64().unwrap(), vec![7.0]);
    let refs = ds(&f, "refs");
    if let H5Value::Reference(r) = refs.values[0] {
        assert!(f.object_at(r).is_some());
    }
}

use lib_jsl_file_io::{MatClass, MatValue, mat_decode_any, netcdf4_decode, NcValue};

#[test]
fn matlab_v73_layout() {
    let p = format!("{}/tests/data/hdf5/matlab73.mat", env!("CARGO_MANIFEST_DIR"));
    let vars = mat_decode_any(&std::fs::read(p).unwrap()).unwrap();
    let get = |n: &str| &vars.iter().find(|(k, _)| k == n).unwrap_or_else(|| panic!("{n}")).1;
    match get("A") {
        MatValue::Numeric { class, dims, real, imag } => {
            assert_eq!((*class, dims.clone(), imag.is_none()), (MatClass::Double, vec![3, 4], true));
            // MATLAB's A(i,j) = i + 3 j, column-major.
            assert_eq!(real, &(0..12).map(|v| v as f64).collect::<Vec<_>>());
        }
        v => panic!("{v:?}"),
    }
    assert_eq!(get("s"), &MatValue::Numeric { class: MatClass::Double, dims: vec![1, 1], real: vec![2.5], imag: None });
    assert_eq!(get("i8"), &MatValue::Numeric { class: MatClass::Int8, dims: vec![1, 3], real: vec![1.0, -2.0, 3.0], imag: None });
    assert_eq!(get("flag"), &MatValue::Logical { dims: vec![1, 3], data: vec![true, false, true] });
    assert_eq!(get("txt").as_string().as_deref(), Some("hello"));
    assert_eq!(get("z"), &MatValue::Numeric { class: MatClass::Double, dims: vec![1, 2], real: vec![1.0, 3.0], imag: Some(vec![2.0, -4.0]) });
    assert_eq!(get("emp"), &MatValue::Numeric { class: MatClass::Double, dims: vec![0, 3], real: vec![], imag: None });
    assert_eq!(get("sp"), &MatValue::Sparse { nrows: 3, ncols: 3, row_indices: vec![0, 2, 1], col_ptr: vec![0, 2, 2, 3], real: vec![4.0, 5.0, 6.0], imag: None, logical: false });
    match get("cel") {
        MatValue::Cell { dims, cells } => {
            assert_eq!(dims, &vec![2, 1]);
            assert_eq!(cells[0], MatValue::Numeric { class: MatClass::Double, dims: vec![1, 1], real: vec![7.0], imag: None });
            assert_eq!(cells[1].as_string().as_deref(), Some("xy"));
        }
        v => panic!("{v:?}"),
    }
    match get("st") {
        MatValue::Struct { fields, elements, .. } => {
            assert_eq!(fields, &vec!["x".to_string(), "y".to_string()]);
            assert_eq!(elements.len(), 1);
            assert_eq!(elements[0][1].as_string().as_deref(), Some("q"));
        }
        v => panic!("{v:?}"),
    }
}

#[test]
fn netcdf4_file() {
    let p = format!("{}/tests/data/hdf5/nc4.nc", env!("CARGO_MANIFEST_DIR"));
    let nc = netcdf4_decode(&std::fs::read(p).unwrap()).unwrap();
    assert_eq!(nc.dimensions, vec![("time".to_string(), Some(5)), ("station".to_string(), Some(4))]);
    assert_eq!(nc.attributes[0], ("title".to_string(), NcValue::Char("a NetCDF-4 test".into())));
    let t = nc.variable("temp").unwrap();
    assert_eq!(t.dims, vec![0, 1]);
    assert_eq!(t.data.to_f64(), (0..20).map(|v| v as f64 * 0.5).collect::<Vec<_>>());
    assert_eq!(nc.variable("station_id").unwrap().data, NcValue::Int(vec![11, 12, 13, 14]));
    assert_eq!(nc.variable("time").unwrap().attributes[0].0, "units");
}

#[test]
fn newest_format_features_are_reported() {
    let p = format!("{}/tests/data/hdf5/latest.h5", env!("CARGO_MANIFEST_DIR"));
    let r = hdf5_decode(&std::fs::read(p).unwrap());
    println!("{:?}", r.as_ref().err());
    assert!(r.is_err());
}
