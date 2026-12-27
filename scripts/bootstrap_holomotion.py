"""Prepare a project-local, pinned checkout. Leave existing HoloMotion installations alone."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/HorizonRobotics/HoloMotion.git"
REVISION = "f52dd81ae935a828b0296f5ee0f833beb7378bf0"
PATCHES = (ROOT / "patches/h1_2.patch", ROOT / "deckmotion/algorithms/ppo_hooks.patch")
ASSETS = Path("holoretarget/assets/unitree_h1_2")


def git(path, *args, capture=False):
    proc = subprocess.run(
        ["git", *args],
        cwd=path,
        check=True,
        env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
        stdout=subprocess.PIPE if capture else None,
        text=True,
    )
    return proc.stdout.strip() if capture else None


def verify(path, marker):
    if git(path, "rev-parse", "HEAD", capture=True) != REVISION:
        raise RuntimeError("Unexpected upstream revision")
    if (path / ".deckmotion").read_text() != marker:
        raise RuntimeError(
            "The bootstrap patches changed. Preserve the old checkout before rebuilding."
        )
    for patch in reversed(PATCHES):
        git(path, "apply", "--reverse", "--check", str(patch))
    subprocess.run([sys.executable, path / ASSETS / "fetch_meshes.py"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Offline Git mirror with the pinned commit")
    parser.add_argument("--mesh-dir", type=Path, help="Offline directory of official H1-2 STLs")
    args = parser.parse_args()
    dest = ROOT / "third_party/HoloMotion"
    dest.parent.mkdir(exist_ok=True)
    marker = "".join(hashlib.sha256(p.read_bytes()).hexdigest() + "\n" for p in PATCHES)
    if dest.exists():
        verify(dest, marker)
        print("Pinned HoloMotion and H1-2 assets already installed.")
        return
    with TemporaryDirectory(dir=dest.parent) as work:
        path = Path(work) / "HoloMotion"
        path.mkdir()
        git(path, "init", "-q")
        git(path, "remote", "add", "origin", UPSTREAM)
        source = str(args.source.resolve(strict=True)) if args.source else "origin"
        git(path, "fetch", "--depth=1", "--no-tags", source, REVISION)
        git(path, "checkout", "-q", "--detach", REVISION)
        for patch in PATCHES:
            git(path, "apply", "--check", str(patch))
            git(path, "apply", str(patch))
        assets = path / ASSETS
        if args.mesh_dir:
            for line in (assets / "checksums.sha256").read_text().splitlines():
                _, name = line.split(maxsplit=1)
                if name.startswith("meshes/"):
                    (assets / "meshes").mkdir(exist_ok=True)
                    shutil.copyfile(args.mesh_dir / Path(name).name, assets / name)
        else:
            subprocess.run([sys.executable, assets / "fetch_meshes.py", "--download"], check=True)
        (path / ".deckmotion").write_text(marker)
        verify(path, marker)
        path.rename(dest)
    print("Ready at third_party/HoloMotion")


if __name__ == "__main__":
    main()
