"""Writes the files for the HDF5 reader's extensible array and layout version 5 tests (needs h5py with
HDF5 >= 2.0 for the last one): extensible.h5, ea_paged.h5.z (zlib of a file whose extensible array has
paged data blocks) and layout5_huge.h5 (datasets whose chunks exceed 4 GiB)."""
import zlib
import h5py
import numpy as np

with h5py.File("extensible.h5", "w", libver="latest") as f:
    d = f.create_dataset("grow", shape=(10, 6), maxshape=(None, 6), chunks=(4, 3), dtype="f8", data=np.arange(60.0).reshape(10, 6))
    d.resize((30, 6))
    d[10:30] = np.arange(120.0).reshape(20, 6) + 1000
    f.create_dataset("grow_cols", shape=(40, 30), maxshape=(40, None), chunks=(7, 4), dtype="i4", data=np.arange(1200, dtype="i4").reshape(40, 30))
    f.create_dataset("grow_z", shape=(2000,), maxshape=(None,), chunks=(3,), dtype="i4", compression="gzip", data=np.arange(2000, dtype="i4") * 5)
    s = f.create_dataset("sparse", shape=(500,), maxshape=(None,), chunks=(1,), dtype="i4", fillvalue=-1)
    s[::37] = np.arange(0, 500, 37, dtype="i4")
    f.create_dataset("fixed_sparse", shape=(40,), chunks=(5,), dtype="f8", fillvalue=2.5)[7:9] = [1.0, 2.0]
    f.create_dataset("unwritten", shape=(5,), dtype="i4", fillvalue=7)

n = 131500  # the first data blocks of 2048 elements (paged) start at about 131 000 chunks
with h5py.File("ea_big.h5", "w", libver="latest") as f:
    f.create_dataset("paged", shape=(n,), maxshape=(None,), chunks=(1,), dtype="i1", data=(np.arange(n) % 251).astype("i1"))
    f.create_dataset("paged_gz", shape=(n,), maxshape=(None,), chunks=(1,), dtype="i1", compression="gzip", compression_opts=1, data=(np.arange(n) % 127).astype("i1"))
open("ea_paged.h5.z", "wb").write(zlib.compress(open("ea_big.h5", "rb").read(), 9))

with h5py.File("layout5_huge.h5", "w", libver=("v200", "v200")) as f:
    f.create_dataset("big", shape=(2**33,), chunks=(2**33,), dtype="u1")
    f.create_dataset("big2", shape=(2**34,), chunks=(2**33,), dtype="u1")

# Filters, datatypes and storage that the reader handles (variants.h5) or names in an error.
with h5py.File("variants.h5", "w") as f:
    f.create_dataset("lzf", data=np.arange(5000, dtype="f8"), chunks=(500,), compression="lzf")
    f.create_dataset("lzf_runs", data=np.tile(np.arange(7, dtype="i2"), 800), chunks=(1000,), compression="lzf")
    rec = np.zeros(3, dtype=[("v", "f8", (4,)), ("n", "i4"), ("m", "i2", (2, 3))])
    rec["v"] = np.arange(12.0).reshape(3, 4)
    rec["n"] = [10, 20, 30]
    rec["m"] = np.arange(18, dtype="i2").reshape(3, 2, 3)
    f.create_dataset("records", data=rec)
    f["committed"] = np.dtype("<f8")
    f.create_dataset("shared_type", data=np.arange(4.0), dtype=f["committed"])
with h5py.File("unsupported_scaleoffset.h5", "w") as f:
    f.create_dataset("d", data=np.arange(5000, dtype="i4"), chunks=(500,), scaleoffset=0)
with h5py.File("unsupported_external.h5", "w") as f:
    f.create_dataset("d", shape=(10,), dtype="i4", external=[("ext.bin", 0, 40)])
with h5py.File("unsupported_virtual.h5", "w") as f:
    f.create_dataset("src", data=np.arange(10.0))
    layout = h5py.VirtualLayout(shape=(10,), dtype="f8")
    layout[:] = h5py.VirtualSource(".", "src", shape=(10,))
    f.create_virtual_dataset("v", layout)
