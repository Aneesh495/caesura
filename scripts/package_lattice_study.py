"""Build the isolated finite-lattice *source* study, without compiling it."""
from pathlib import Path
import argparse
import io
import json
import hashlib
import struct
import tarfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "caesura/mathematics/__init__.py", "caesura/mathematics/__main__.py",
    "caesura/mathematics/lattice.pyx", "docs/lattice-mathematics.md",
    "tests/test_lattice_mathematics.py", "LICENSE",
)
SETUP = """from setuptools import setup, Extension
from Cython.Build import cythonize
setup(name="caesura-lattice-study", version="0.1.0", license="Apache-2.0",
      packages=["caesura", "caesura.mathematics"],
      ext_modules=cythonize([Extension("caesura.mathematics.lattice",
                                      ["caesura/mathematics/lattice.pyx"])],
                            compiler_directives={"language_level": 3}))
"""
BUILD = """[build-system]
requires = ["setuptools>=68", "wheel", "Cython>=3"]
build-backend = "setuptools.build_meta"
"""

def stored_gzip(data):
    """Fixed uncompressed DEFLATE blocks: reproducible across zlib versions."""
    result = bytearray(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff")
    # Include one empty final block if data is empty.
    for offset in range(0, max(1, len(data)), 65535):
        chunk = data[offset:offset + 65535]
        result.append(int(offset + len(chunk) == len(data)))
        result.extend(struct.pack("<HH", len(chunk), 65535 - len(chunk)))
        result.extend(chunk)
    result.extend(struct.pack("<II", zlib.crc32(data), len(data) & 0xffffffff))
    return bytes(result)

def package():
    files = {p: (ROOT / p).read_bytes() for p in FILES}
    files["caesura/__init__.py"] = b'"""Isolated finite-lattice mathematics study."""\n'
    files["setup.py"] = SETUP.encode("ascii")
    files["pyproject.toml"] = BUILD.encode("ascii")
    files["MANIFEST.in"] = b"include LICENSE\ninclude caesura/mathematics/lattice.pyx\ninclude docs/lattice-mathematics.md\ninclude tests/test_lattice_mathematics.py\n"
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    files["source-manifest.json"] = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("caesura-lattice-study-0.1.0/" + name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return stored_gzip(tar_bytes.getvalue())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = package()
    args.output.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest())

if __name__ == "__main__":
    main()
