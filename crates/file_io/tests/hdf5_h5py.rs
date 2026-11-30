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
            // The file's members are x, y; MATLAB_fields says y, x.
            assert_eq!(fields, &vec!["y".to_string(), "x".to_string()]);
            assert_eq!(elements.len(), 1);
            assert_eq!(elements[0][0].as_string().as_deref(), Some("q"));
        }
        v => panic!("{v:?}"),
    }
}

#[test]
fn netcdf4_file() {
    let p = format!("{}/tests/data/hdf5/nc4.nc", env!("CARGO_MANIFEST_DIR"));
    let nc = netcdf4_decode(&std::fs::read(p).unwrap()).unwrap();
    // `time` is the unlimited dimension, with 5 records so far.
    assert_eq!(nc.dimensions, vec![("time".to_string(), None), ("station".to_string(), Some(4))]);
    assert_eq!(nc.numrecs, 5);
    // `sub/x` is a variable of the group `sub`.
    assert_eq!(nc.variable("sub/x").unwrap().data.to_f64(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(nc.attributes[0], ("title".to_string(), NcValue::Char("a NetCDF-4 test".into())));
    let t = nc.variable("temp").unwrap();
    assert_eq!(t.dims, vec![0, 1]);
    assert_eq!(t.data.to_f64(), (0..20).map(|v| v as f64 * 0.5).collect::<Vec<_>>());
    assert_eq!(nc.variable("station_id").unwrap().data, NcValue::Int(vec![11, 12, 13, 14]));
    assert_eq!(nc.variable("time").unwrap().attributes[0].0, "units");
}

#[test]
fn newest_format_file_is_read() {
    // latest.h5 is written with libver='latest': layout version 4 chunk indexes among others.
    let f = load("latest.h5");
    assert!(!f.root.members.is_empty());
}

#[test]
fn dense_links_and_attributes() {
    // h5py with libver='latest': 20 datasets and 15 attributes in the root group, a subgroup of 12.
    let f = load("dense.h5");
    assert_eq!(f.root.members.len(), 21);
    assert_eq!(ds(&f, "ds07").to_f64().unwrap(), vec![7.0, 8.0, 9.0, 10.0]);
    assert_eq!(f.root.attributes.len(), 15);
    assert_eq!(f.root.attributes.iter().find(|(n, _)| n == "attr10").map(|(_, a)| a).unwrap().to_f64().unwrap(), vec![15.0]);
    match f.root.get("sub").unwrap() {
        H5Object::Group(g) => assert_eq!(g.members.len(), 12),
        _ => panic!("sub is a group"),
    }
}

#[test]
fn netcdf4_with_many_variables() {
    let p = format!("{}/tests/data/hdf5/nc4_many.nc", env!("CARGO_MANIFEST_DIR"));
    let nc = netcdf4_decode(&std::fs::read(p).unwrap()).unwrap();
    assert_eq!(nc.variables.len(), 15);
    assert_eq!(nc.attributes.len(), 15);
    assert_eq!(nc.variable("v09").unwrap().data.to_f64(), (0..6).map(|i| (i * 10) as f64).collect::<Vec<_>>());
    assert_eq!(nc.variable("v03").unwrap().attributes[0], ("units".to_string(), NcValue::Char("u3".into())));
    assert_eq!(nc.variable("series").unwrap().data.to_f64(), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn version_2_btrees_of_several_levels() {
    // 1500 links and 400 attributes: the indexes have internal nodes.
    let f = load("deep_btree.h5");
    assert_eq!(f.root.members.len(), 1500);
    assert!(f.root.get("g0000").is_some() && f.root.get("g1499").is_some());
    assert_eq!(f.root.attributes.len(), 400);
    let a = f.root.attributes.iter().find(|(n, _)| n == "a399").unwrap();
    assert_eq!(a.1.to_f64().unwrap(), vec![399.0]);
}

#[test]
fn layout_version_4_chunk_indexes() {
    let f = load_ok("layout4.h5");
    let seq = |n: usize| (0..n).map(|v| v as f64).collect::<Vec<_>>();
    for name in ["single", "fixed", "fixed_plain", "btree"] {
        let d = ds(&f, name);
        assert_eq!(d.to_f64().unwrap(), seq(d.values.len()), "{name}");
    }
    assert_eq!(ds(&f, "shuf").to_f64().unwrap(), (0..777).map(|v| (v * v) as f64).collect::<Vec<_>>());
    // Fixed arrays with more than 2^10 chunks are paged.
    assert_eq!(ds(&f, "paged").to_f64().unwrap(), seq(5000));
    assert_eq!(ds(&f, "paged_gz").to_f64().unwrap(), seq(6000));
    // Extensible arrays (resizable datasets of the newest format).
    assert_eq!(ds(&load("layout4_ext.h5"), "ext").to_f64().unwrap(), seq(12));
}

fn load_ok(name: &str) -> lib_jsl_file_io::Hdf5File {
    load(name)
}

/// Files written by MATLAB (R2019, "MATLAB 7.3 MAT-file, Platform: GLNXA64") that the matio project
/// ships as test data (BSD-2-Clause, https://github.com/tbeu/matio, `share/`).
#[test]
fn matlab_written_v73_files() {
    let get = |vars: &[(String, MatValue)], n: &str| vars.iter().find(|(k, _)| k == n).unwrap_or_else(|| panic!("{n}")).1.clone();
    let path = |f: &str| format!("{}/tests/data/hdf5/{f}", env!("CARGO_MANIFEST_DIR"));
    let one_to_fifty: Vec<f64> = (1..=50).map(|v| v as f64).collect();
    let vars = mat_decode_any(&std::fs::read(path("matio_test_le_hdf5.mat")).unwrap()).unwrap();
    assert_eq!(vars.len(), 19);
    for (name, class) in [("d", MatClass::Double), ("s", MatClass::Single), ("i32", MatClass::Int32), ("i16", MatClass::Int16), ("i8", MatClass::Int8)] {
        assert_eq!(get(&vars, name), MatValue::Numeric { class, dims: vec![5, 10], real: one_to_fifty.clone(), imag: None }, "{name}");
    }
    assert_eq!(get(&vars, "d_in_tag"), MatValue::Numeric { class: MatClass::Double, dims: vec![1, 4], real: vec![1.0, 2.0, 3.0, 4.0], imag: None });
    assert_eq!(get(&vars, "c_in_tag").as_string().as_deref(), Some("1234"));
    // A 2 × 11 character array ("char array1", "char array2"), column-major.
    match get(&vars, "c") {
        MatValue::Char { dims, chars } => {
            assert_eq!(dims, vec![2, 11]);
            let rows: Vec<String> = (0..2).map(|i| (0..11).map(|j| chars[i + 2 * j]).collect()).collect();
            assert_eq!(rows, ["char array1", "char array2"]);
        }
        v => panic!("{v:?}"),
    }
    // Sparse: a 5 × 10 matrix with every second column empty, and a diagonal one.
    match get(&vars, "sp") {
        MatValue::Sparse { nrows, ncols, col_ptr, real, .. } => {
            assert_eq!((nrows, ncols), (5, 10));
            assert_eq!(col_ptr, vec![0, 5, 5, 10, 10, 15, 15, 20, 20, 25, 25]);
            assert_eq!(real.iter().take(6).copied().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 11.0]);
        }
        v => panic!("{v:?}"),
    }
    match get(&vars, "sp_diag") {
        MatValue::Sparse { nrows, ncols, real, .. } => assert_eq!((nrows, ncols, real), (10, 10, (1..=10).map(|v| v as f64).collect())),
        v => panic!("{v:?}"),
    }
    // A structure's fields come in MATLAB's order (MATLAB_fields), not the file's alphabetical one.
    match get(&vars, "easy") {
        MatValue::Struct { dims, fields, elements } => {
            assert_eq!((dims, fields.as_slice()), (vec![1, 1], ["d", "s", "i32", "i16", "i8", "c"].map(String::from).as_slice()));
            assert_eq!(elements[0][0], get(&vars, "d"));
        }
        v => panic!("{v:?}"),
    }
    // A cell array of 3 × 2 cells, structures in cells, and nested structures.
    match get(&vars, "cells") {
        MatValue::Cell { dims, cells } => {
            assert_eq!((dims, cells.len()), (vec![3, 2], 6));
            assert_eq!(cells[0], get(&vars, "d"));
        }
        v => panic!("{v:?}"),
    }
    assert!(matches!(get(&vars, "cells_with_structs"), MatValue::Cell { .. }));
    match get(&vars, "struct_nested") {
        MatValue::Struct { fields, elements, .. } => {
            assert!(fields.contains(&"easy".to_string()));
            assert!(matches!(elements[0][fields.iter().position(|f| f == "easy").unwrap()], MatValue::Struct { .. }));
        }
        v => panic!("{v:?}"),
    }
    // The second file: a 2 × 3 structure array with names, read element by element.
    let vars = mat_decode_any(&std::fs::read(path("matio_test_file_hdf5.mat")).unwrap()).unwrap();
    match get(&vars, "structure") {
        MatValue::Struct { dims, fields, elements } => {
            assert_eq!((dims, fields.len(), elements.len()), (vec![2, 3], 3, 6));
            let name = fields.iter().position(|f| f == "name").unwrap();
            let names: Vec<String> = elements.iter().map(|e| e[name].as_string().unwrap()).collect();
            assert_eq!(names, ["double variable", "single variable", "int32 variable", "structure variable", "cell array", "int8 variable"]);
        }
        v => panic!("{v:?}"),
    }
}

#[test]
fn extensible_array_chunk_indexes_and_fill_values() {
    let f = load("extensible.h5");
    let mut grow = (0..60).map(|v| v as f64).collect::<Vec<_>>();
    grow.extend((0..120).map(|v| v as f64 + 1000.0));
    assert_eq!(ds(&f, "grow").shape, vec![30, 6]);
    assert_eq!(ds(&f, "grow").to_f64().unwrap(), grow);
    // The unlimited dimension is the last: the chunk index runs over the others fastest.
    assert_eq!(ds(&f, "grow_cols").shape, vec![40, 30]);
    assert_eq!(ds(&f, "grow_cols").to_f64().unwrap(), (0..1200).map(|v| v as f64).collect::<Vec<_>>());
    assert_eq!(ds(&f, "grow_z").to_f64().unwrap(), (0..2000).map(|v| v as f64 * 5.0).collect::<Vec<_>>());
    // Chunks that were never written read as the fill value.
    let sparse: Vec<f64> = (0..500).map(|v| if v % 37 == 0 { v as f64 } else { -1.0 }).collect();
    assert_eq!(ds(&f, "sparse").to_f64().unwrap(), sparse);
    let mut fixed = vec![2.5; 40];
    fixed[7] = 1.0;
    fixed[8] = 2.0;
    assert_eq!(ds(&f, "fixed_sparse").to_f64().unwrap(), fixed);
    assert_eq!(ds(&f, "unwritten").to_f64().unwrap(), vec![7.0; 5]);
    match f.root.path("grow").unwrap() {
        H5Object::Dataset(d) => assert_eq!(d.max_shape, vec![None, Some(6)]),
        _ => panic!("not a dataset"),
    }
}

#[test]
fn extensible_array_with_paged_data_blocks() {
    // 131 500 one-element chunks: the data blocks of the later super blocks hold 2048 elements and are paged.
    let z = std::fs::read(format!("{}/tests/data/hdf5/ea_paged.h5.z", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let f = hdf5_decode(&lib_jsl_file_io::deflate::zlib_decompress(&z).unwrap()).unwrap();
    let n = 131_500usize;
    assert_eq!(ds(&f, "paged").to_f64().unwrap(), (0..n).map(|i| ((i % 251) as u8) as i8 as f64).collect::<Vec<_>>());
    assert_eq!(ds(&f, "paged_gz").to_f64().unwrap(), (0..n).map(|i| (i % 127) as f64).collect::<Vec<_>>());
}

#[test]
fn layout_version_5_is_read_and_huge_datasets_are_refused_cleanly() {
    // HDF5 2.0 writes layout version 5 for chunks over 4 GiB. The datasets of this file are 8 and 16 GiB.
    let p = format!("{}/tests/data/hdf5/layout5_huge.h5", env!("CARGO_MANIFEST_DIR"));
    let err = hdf5_decode(&std::fs::read(p).unwrap()).unwrap_err();
    assert!(format!("{err:?}").contains("too large to read into memory"), "{err:?}");
}

#[test]
fn lzf_array_and_committed_datatypes() {
    let f = load("variants.h5");
    assert_eq!(ds(&f, "lzf").to_f64().unwrap(), (0..5000).map(|v| v as f64).collect::<Vec<_>>());
    // Runs of repeated values exercise the back-references of LZF.
    assert_eq!(ds(&f, "lzf_runs").to_f64().unwrap(), (0..5600).map(|i| (i % 7) as f64).collect::<Vec<_>>());
    // A datatype committed to the file (shared by reference to its object header).
    assert_eq!(ds(&f, "shared_type").to_f64().unwrap(), vec![0.0, 1.0, 2.0, 3.0]);
    // A compound with array members.
    let rec = ds(&f, "records");
    let floats = |v: &H5Value| match v {
        H5Value::Sequence(s) => s.iter().map(|x| if let H5Value::Float(f) = x { *f } else if let H5Value::Int(i) = x { *i as f64 } else { f64::NAN }).collect::<Vec<_>>(),
        other => panic!("{other:?}"),
    };
    match &rec.values[1] {
        H5Value::Compound(m) => {
            assert_eq!(m[0].0, "v");
            assert_eq!(floats(&m[0].1), vec![4.0, 5.0, 6.0, 7.0]);
            assert_eq!(m[1].1, H5Value::Int(20));
            assert_eq!(floats(&m[2].1), vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        }
        v => panic!("{v:?}"),
    }
}

#[test]
fn unsupported_storage_and_filters_are_named() {
    for (file, what) in [("unsupported_scaleoffset.h5", "scale-offset"), ("unsupported_external.h5", "external"), ("unsupported_virtual.h5", "virtual")] {
        let p = format!("{}/tests/data/hdf5/{file}", env!("CARGO_MANIFEST_DIR"));
        let e = hdf5_decode(&std::fs::read(p).unwrap()).unwrap_err();
        assert!(format!("{e:?}").contains(what), "{file}: {e:?}");
    }
}
