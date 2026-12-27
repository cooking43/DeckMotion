"""Exercise the release installer without network access or model weights."""

import json
import stat
from hashlib import sha256
from zipfile import ZipFile, ZipInfo

import pytest

from deckmotion.artifacts import install


def fixture(tmp_path, name="sample/a.txt", symlink=False):
    source = tmp_path / "release.zip"
    with ZipFile(source, "w") as archive:
        entry = ZipInfo(name)
        if symlink:
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(entry, b"test")
    spec = {
        "name": source.name,
        "bytes": source.stat().st_size,
        "content_bytes": 4,
        "folder": "sample",
        "base": "dataset",
        "sha256": sha256(source.read_bytes()).hexdigest(),
    }
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/releases.json").write_text(json.dumps({"assets": {"sample": spec}}))
    return source


def test_offline_install_preserves_existing(tmp_path):
    fixture(tmp_path)
    target = install("sample", tmp_path, root=tmp_path)
    assert (target / "a.txt").read_bytes() == b"test"
    with pytest.raises(FileExistsError):
        install("sample", tmp_path, root=tmp_path)


@pytest.mark.parametrize(
    "name", ["../a.txt", "sample/../../a.txt", "/a.txt", "other/a.txt", "sample/a\\b"]
)
def test_unexpected_path(tmp_path, name):
    fixture(tmp_path, name)
    with pytest.raises(ValueError, match="Unexpected archive entry"):
        install("sample", tmp_path, root=tmp_path)
    assert not list((tmp_path / "dataset").iterdir())


def test_link(tmp_path):
    fixture(tmp_path, symlink=True)
    with pytest.raises(ValueError, match="Unexpected archive entry"):
        install("sample", tmp_path, root=tmp_path)


def test_changed_bytes(tmp_path):
    source = fixture(tmp_path)
    blob = source.read_bytes()
    source.write_bytes(blob[:-1] + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        install("sample", tmp_path, root=tmp_path)
    assert not list((tmp_path / "dataset").iterdir())
