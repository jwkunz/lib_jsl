"""NumPy-written .npz archives for release 2.24.0, and what NumPy reads from them.

Writes into crates/file_io/tests/data/npz:
  numpy_savez_positional.npz   np.savez(f, a, b, c)             arr_0, arr_1, arr_2
  numpy_savez_named.npz        np.savez(f, **arrays)            stored members
  numpy_savez_compressed.npz   np.savez_compressed(f, **arrays) deflated members
  python_descriptors.npz       zipfile on a non-seekable stream: data descriptors after every member
  numpy_exotic.npz             big-endian, Fortran-order and half-precision arrays
and reference.txt with one line per member:  file <TAB> member <TAB> FNV-1a hash of the member
as `np.save` writes it after conversion to little-endian, C order (half widened to single), which
is what the library's `npy_encode` produces from what it reads.

    python book/generator/data/make_npz_refs.py
"""

import io
import os
import struct
import zipfile

import numpy as np

dst = os.path.join(os.path.dirname(__file__), "..", "..", "..", "crates", "file_io", "tests", "data", "npz")
os.makedirs(dst, exist_ok=True)

arrays = {
    "f8": (np.arange(6) * 1.5 - 2).reshape(2, 3),
    "i2": np.array([1, -2, 300, -400], dtype=np.int16),
    "flags": np.array([True, False, True]),
    "cplx": np.array([1 + 2j, -0.5j]),
    "scalar": np.array(7, dtype=np.uint8),
    "ramp": (np.arange(2000) % 17).astype(np.float64),
}
exotic = {
    "be_i4": np.array([1, -2, 70000], dtype=">i4"),
    "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    "half": np.array([0.5, -1.25, 65504.0, 2.0 ** -14], dtype=np.float16),
}

np.savez(f"{dst}/numpy_savez_positional.npz", arrays["f8"], arrays["i2"], arrays["flags"])
np.savez(f"{dst}/numpy_savez_named.npz", **arrays)
np.savez_compressed(f"{dst}/numpy_savez_compressed.npz", **arrays)
np.savez(f"{dst}/numpy_exotic.npz", **exotic)


class Unseekable(io.RawIOBase):
    """A write-only stream that cannot seek, so that zipfile writes data descriptors."""

    def __init__(self, path):
        self.f = open(path, "wb")

    def writable(self):
        return True

    def write(self, b):
        return self.f.write(b)

    def close(self):
        self.f.close()
        super().close()


stream = Unseekable(f"{dst}/python_descriptors.npz")
with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as zf:
    for name in ("f8", "ramp"):
        buf = io.BytesIO()
        np.save(buf, arrays[name])
        with zf.open(name + ".npy", "w") as member:
            member.write(buf.getvalue())
stream.close()


def fnv(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def normalised(a):
    """What `npy_encode` writes for what the library reads: little-endian, C order, half widened."""
    dt = np.dtype("<f4") if a.dtype == np.float16 else a.dtype.newbyteorder("<")
    buf = io.BytesIO()
    np.save(buf, a.astype(dt, order="C"))
    return buf.getvalue()


lines = []
for name in sorted(os.listdir(dst)):
    if not name.endswith(".npz"):
        continue
    with np.load(f"{dst}/{name}") as z:
        for member in z.files:
            lines.append(f"{name}\t{member}\t{fnv(normalised(z[member]))}")
open(f"{dst}/reference.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
for name in sorted(os.listdir(dst)):
    if name.endswith(".npz"):
        z = zipfile.ZipFile(f"{dst}/{name}")
        print(name, os.path.getsize(f"{dst}/{name}"), [(i.filename, i.compress_type, bool(i.flag_bits & 8)) for i in z.infolist()][:2])
