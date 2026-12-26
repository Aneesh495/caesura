"""Independent source archive checks, not a substitute for native installation."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import runpy
import tarfile

ROOT = Path(__file__).resolve().parents[1]

def test_reproducible_source_archive_binds_every_file():
    package = runpy.run_path(str(ROOT / "scripts/package_lattice_study.py"))["package"]
    first, second = package(), package()
    assert first == second
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(first)), mode="r:") as archive:
        members = archive.getmembers()
        assert [m.name for m in members] == sorted(m.name for m in members)
        assert all(m.isfile() and m.uid == m.gid == m.mtime == 0 and m.mode == 0o644 for m in members)
        data = {m.name.split("/", 1)[1]: archive.extractfile(m).read() for m in members}
    hashes = json.loads(data.pop("source-manifest.json"))
    assert hashes == {path: hashlib.sha256(value).hexdigest() for path, value in data.items()}
    assert data["caesura/mathematics/lattice.pyx"] == (ROOT / "caesura/mathematics/lattice.pyx").read_bytes()
    assert set(data) == {"caesura/__init__.py", "caesura/mathematics/__init__.py",
                          "caesura/mathematics/__main__.py", "caesura/mathematics/lattice.pyx",
                          "docs/lattice-mathematics.md", "tests/test_lattice_mathematics.py",
                          "setup.py", "pyproject.toml", "MANIFEST.in", "LICENSE"}


def test_stored_gzip_across_block_boundaries():
    stored = runpy.run_path(str(ROOT / "scripts/package_lattice_study.py"))["stored_gzip"]
    for length in (0, 1, 65534, 65535, 65536, 131070, 131071):
        payload = bytes(i % 251 for i in range(length))
        assert gzip.decompress(stored(payload)) == payload
        assert stored(payload) == stored(payload)
