"""Fetch pinned archives into a staging directory and install one verified tree."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _unpack(archive: Path, stage: Path, spec: dict) -> Path:
    if archive.stat().st_size != spec["bytes"] or digest(archive) != spec["sha256"]:
        raise ValueError(f"Archive length or SHA-256 mismatch for {archive.name}")
    directory = stage / spec["folder"]
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if not entries or sum(entry.file_size for entry in entries) != spec["content_bytes"]:
            raise ValueError("Unexpected uncompressed size")
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in entry.filename
                or ":" in entry.filename
                or not path.is_relative_to(spec["folder"])
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError(f"Unexpected archive entry {entry.filename}")
            target = stage / path
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest, 2**20)
    if not directory.is_dir():
        raise ValueError("Missing release directory")
    return directory


def install(key: str, from_dir: Path | None = None, *, root: Path = ROOT) -> Path:
    manifest = json.loads((root / "assets/releases.json").read_text())
    spec = manifest["assets"][key]
    target = root / spec["base"] / spec["folder"]
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"Preserving existing {target}. Choose only uninstalled assets.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        stage = Path(folder)
        if from_dir is None:
            url = (
                f"https://github.com/{manifest['repository']}/releases/download/"
                f"{manifest['tag']}/{spec['name']}"
            )
            print(f"Downloading {spec['name']} ({spec['bytes']:,} bytes)", flush=True)
            archive = stage / spec["name"]
            with urlopen(url, timeout=120) as src, archive.open("xb") as dest:
                size = 0
                while chunk := src.read(2**20):
                    size += len(chunk)
                    if size > spec["bytes"]:
                        raise ValueError("Remote archive exceeds the pinned size")
                    dest.write(chunk)
        else:
            archive = from_dir / spec["name"]
        directory = _unpack(archive, stage, spec)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        directory.rename(target)
    print(f"Verified and installed {target.relative_to(root)}")
    return target
