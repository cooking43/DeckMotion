"""Session-disjoint clip index and the five-frame look-ahead sampling rule."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


def window_intervals(length: int, max_length: int = 300, min_length: int = 50):
    """Yield half-open intervals, covering every start with five real future frames."""
    if not 5 < min_length <= max_length or length < min_length:
        raise ValueError("The clip and windows must support five future frames")
    start = 0
    while True:
        end = min(start + max_length, length)
        yield start, end
        if end == length:
            return
        # The next current frame is end - 5. Back up for a short final window.
        start = min(end - 5, length - min_length)


def _relative_file(root: Path, name: str) -> Path:
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Expected a relative dataset path, got {name!r}")
    path = (root / name).resolve(strict=True)
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Invalid dataset file {name!r}")
    return path


@dataclass(frozen=True)
class Clip:
    """A contiguous interval on the session clock and its paired references."""

    clip_key: str
    session_id: str
    start_frame: int
    length: int
    robot_manifest: Path
    platform: Path
    world_from_base_xyzw: tuple[float, ...]
    robot_start: int = 0

    def load_robot(self) -> dict[str, np.ndarray]:
        """Read the unnormalized H1-2 reference in the shared session frame."""
        with h5py.File(self.robot_manifest.with_name("motion.h5"), "r") as data:
            return {k: data[k][:] for k in ("ref_root_pos", "ref_root_rot", "ref_dof_pos")}

    def load_platform(self) -> dict[str, np.ndarray]:
        """Return the clip's measured deck orientations and projected targets."""
        with np.load(self.platform, allow_pickle=False) as data:
            return dict(data)


class Corpus:
    """Load the ordered 'train' or 'test' split relative to corpus.json."""

    def __init__(self, manifest_path: str | Path, *, split: str):
        path = Path(manifest_path).resolve(strict=True)
        self.root = path.parent
        index = json.loads(path.read_text(encoding="utf-8"))
        if index["schema"] != "deckmotion-v1" or index["split_unit"] != "session":
            raise ValueError("Expected a DeckMotion v1 session split")
        if split not in ("train", "test"):
            raise ValueError("Choose 'train' or 'test'")
        if index["reference_hz"] != 50 or index["physics_hz"] != 200:
            raise ValueError("Expected 50 Hz references and 200 Hz targets")
        self.split = split
        self.sessions = {}
        self.by_clip: dict[str, Clip] = {}
        self.manifests: list[str] = []
        self.training_windows = _relative_file(self.root, index["training_windows"])
        self.skeleton = json.loads(_relative_file(self.root, index["skeleton"]).read_text())
        for name in ("train", "test"):
            assigned = {sid for sid, s in index["sessions"].items() if s["split"] == name}
            if assigned != set(index["split_protocol"][f"{name}_sessions"]):
                raise ValueError("Session split differs from the split protocol")
        used = set()
        for entry in index["entries"]:
            key = entry["clip_id"]
            sid = entry["session_id"]
            session = index["sessions"][sid]
            if session["split"] != entry["split"] or entry["split"] not in (
                "train",
                "test",
            ):
                raise ValueError(f"Inconsistent session split for {key}")
            if key in used:
                raise ValueError(f"Duplicate clip {key}")
            used.add(key)
            if entry["split"] != split:
                continue
            start, length = entry["start_frame"], entry["length"]
            if start < 0 or length < 50 or start + length > session["frames"]:
                raise ValueError(f"Invalid session interval for {key}")
            manifest = _relative_file(self.root, entry["robot_manifest"])
            robot = json.loads(manifest.read_text())
            if (
                list(robot["clips"]) != [key]
                or robot["clips"][key]["length"] != length
                or robot["clips"][key]["start"] != 0
                or robot["clips"][key]["metadata"]["session_id"] != sid
                or robot["clips"][key]["metadata"]["motion_fps"] != 50
                or [shard["file"] for shard in robot["hdf5_shards"]] != ["motion.h5"]
                or robot["robot"] != "unitree_h1_2"
                or robot["root_quaternion_order"] != "xyzw"
            ):
                raise ValueError(f"Incompatible H1-2 manifest for {key}")
            _relative_file(manifest.parent, "motion.h5")
            self.sessions[sid] = session
            self.by_clip[key] = Clip(
                key,
                sid,
                start,
                length,
                manifest,
                _relative_file(self.root, entry["platform"]),
                tuple(session["world_from_base_xyzw"]),
            )
            self.manifests.append(str(manifest))
        if not self.by_clip or set(self.sessions) != set(
            index["split_protocol"][f"{split}_sessions"]
        ):
            raise ValueError(f"Missing sessions or empty split {split!r}")

    def load_session(self, session_id: str) -> dict[str, np.ndarray]:
        """Read one full 50 Hz PN3/H30 record, including validity and gap masks."""
        path = _relative_file(self.root, self.sessions[session_id]["file"])
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
