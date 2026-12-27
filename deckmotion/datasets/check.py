"""Validate the released data on CPU, optionally starting from native-rate samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation, Slerp

from .corpus import Corpus, _relative_file, window_intervals


def check_files(root: Path):
    root = root.resolve(strict=True)
    checked = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        file = _relative_file(root, name)
        if file in checked or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {name}")
        checked.add(file)
    if not checked:
        raise ValueError("Empty checksum list")


def _check_alignment(session, raw):
    """Recompute each interpolant from its two native source rows."""
    for source in ("pn3", "h30"):
        left, right = session[f"{source}_bracket"].T
        stamp = raw[f"{source}_time_ns"]
        elapsed = session["time_ns"] - stamp[left]
        gap = stamp[right] - stamp[left]
        if np.any((gap <= 0) | (elapsed < 0) | (elapsed > gap)):
            raise ValueError(f"Invalid {source} brackets")
        fraction = elapsed / gap
        if source == "pn3":
            channels = raw["pn3_channels"].astype(np.float64)
            native = channels[..., :3]
            aligned = session["pn3_position_cm"]
            rotation = Rotation.from_euler("YXZ", channels[..., 3:].reshape(-1, 3), degrees=True)
            fraction = fraction[:, None, None]
            quats = rotation.as_quat().reshape(len(stamp), 59, 4)
        else:
            native = np.deg2rad(raw["h30_gyro"] * 1e-6)
            aligned = session["h30_gyro_rad_s"]
            quats = raw["h30_quat_wxyz"][:, [1, 2, 3, 0]] * 1e-6
            fraction = fraction[:, None]
        assert_allclose(
            native[left] + (native[right] - native[left]) * fraction,
            aligned,
            atol=1e-9,
            rtol=0,
        )
        # Q(t) = Q0 exp(t log(Q0^-1 Q1)), with t in [0,1].
        first = Rotation.from_quat(quats[left].reshape(-1, 4))
        last = Rotation.from_quat(quats[right].reshape(-1, 4))
        delta = (first.inv() * last).as_rotvec().reshape(aligned.shape)
        expected = first * Rotation.from_rotvec((delta * fraction).reshape(-1, 3))
        actual = Rotation.from_quat(session[f"{source}_quat_xyzw"].reshape(-1, 4))
        assert_allclose((expected.inv() * actual).magnitude(), 0, atol=1e-9, rtol=0)


def _check_clip(clip, session, meta):
    rows = slice(clip.start_frame, clip.start_frame + clip.length)
    if (
        not session["pair_valid"][rows].all()
        or session["continuity_barrier_before"][rows][1:].any()
    ):
        raise ValueError(f"Clip crosses a discontinuity in {clip.clip_key}")
    robot = clip.load_robot()
    for key, width in (("ref_root_pos", 3), ("ref_root_rot", 4), ("ref_dof_pos", 27)):
        values = robot[key]
        if (
            values.shape != (clip.length, width)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid {key} in {clip.clip_key}")
    assert_allclose(np.linalg.norm(robot["ref_root_rot"], axis=1), 1, atol=1e-5)
    platform = clip.load_platform()
    assert_array_equal(platform["time_ns"], session["time_ns"][rows])
    valid = np.ones((clip.length, 4), dtype=bool)
    valid[-1, 1:] = False
    assert_array_equal(platform["valid"], valid)
    base = Rotation.from_quat(meta["base_from_imu_world_xyzw"])
    deck = base * Rotation.from_quat(session["h30_quat_xyzw"][rows])
    assert_allclose(deck.as_quat(), platform["deck_in_base_xyzw"], atol=1e-12, rtol=0)
    ticks = np.arange(4 * (clip.length - 1) + 1)
    measured = Slerp(ticks[::4], deck)(ticks)
    angles = measured.as_euler("yxz")[:, :2]
    residual = (Rotation.from_euler("yx", angles).inv() * measured).magnitude()
    if residual.max() > 0.01:
        raise ValueError(f"Excessive two-axis projection error in {clip.clip_key}")
    assert_allclose(residual[::4], platform["residual_rad"], atol=1e-12, rtol=0)
    assert_allclose(angles[:, ::-1], platform["gimbal_rad"][valid], atol=1e-7, rtol=0)


def check(data_dir: Path, *, raw: bool = False):
    root = data_dir / "deckmotion-v1"
    native = data_dir / "deckmotion-raw-v1"
    check_files(root)
    if raw:
        check_files(native)
        native_index = json.loads((native / "corpus.json").read_text())
        recordings = {s["session_id"]: s for s in native_index["sessions"]}
        if len(recordings) != len(native_index["sessions"]) or len(recordings) != 43:
            raise ValueError("Invalid native-rate session inventory")
    totals = {}
    for split, expected in (("train", (39, 65, 58168)), ("test", (4, 7, 5984))):
        corpus = Corpus(root / "corpus.json", split=split)
        clips = corpus.by_clip.values()
        totals[split] = (len(corpus.sessions), len(clips), sum(c.length for c in clips))
        if totals[split] != expected:
            raise ValueError(f"Unexpected {split} inventory {totals[split]}")
        for sid, meta in corpus.sessions.items():
            session = corpus.load_session(sid)
            assert_array_equal(session["time_ns"], np.arange(meta["frames"]) * 20_000_000)
            assert_array_equal(session["pair_valid"], session["pn3_valid"] & session["h30_valid"])
            if raw:
                record = recordings[sid]
                if record["split"] != split or record["file"] != meta["file"]:
                    raise ValueError(f"Native-rate session mismatch for {sid}")
                with np.load(
                    _relative_file(native.resolve(), meta["file"]), allow_pickle=False
                ) as data:
                    for source in ("pn3", "h30"):
                        if len(data[f"{source}_time_ns"]) != record[f"{source}_frames"]:
                            raise ValueError(f"Native-rate frame count mismatch in {sid}")
                    _check_alignment(session, data)
            for clip in clips:
                if clip.session_id == sid:
                    _check_clip(clip, session, meta)
        if split == "train":
            windows = [
                {"clip": c.clip_key, "start": a, "length": b - a}
                for c in clips
                for a, b in window_intervals(c.length)
            ]
            if len(windows) != 229 or windows != json.loads(corpus.training_windows.read_text()):
                raise ValueError("Training windows do not match the published partition")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Parent of the extracted archive directories",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Reconstruct PN3 and H30 measurements from native samples",
    )
    args = parser.parse_args()
    for partition, (sessions, clips, frames) in check(args.data_dir, raw=args.raw).items():
        print(f"{partition} passed with {sessions} sessions, {clips} clips and {frames} frames")
