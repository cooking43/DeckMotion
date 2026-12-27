"""Offline corpus checks. Optional integration tests use the extracted archive."""

import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from deckmotion.datasets import Corpus, window_intervals
from deckmotion.datasets.check import check, check_files


@pytest.mark.parametrize("length", [50, 51, 299, 300, 301, 344, 345, 346, 594, 595, 596, 1500])
def test_coverage(length):
    intervals = list(window_intervals(length))
    assert intervals[0][0] == 0 and intervals[-1][1] == length
    assert all(50 <= b - a <= 300 for a, b in intervals)
    assert all(a < c <= b - 5 for (a, b), (c, _) in pairwise(intervals))
    assert {t for a, b in intervals for t in range(a, b - 5)} == set(range(length - 5))


def test_tail_overlap():
    assert list(window_intervals(1500)) == [
        (0, 300),
        (295, 595),
        (590, 890),
        (885, 1185),
        (1180, 1480),
        (1450, 1500),
    ]
    with pytest.raises(ValueError):
        list(window_intervals(49))


def test_manifest_rejects_cross_split_session(tmp_path):
    (tmp_path / "skeleton.json").write_text("{}")
    (tmp_path / "training_windows.json").write_text("[]")
    path = tmp_path / "corpus.json"
    index = {
        "schema": "deckmotion-v1",
        "split_unit": "session",
        "reference_hz": 50,
        "physics_hz": 200,
        "training_windows": "training_windows.json",
        "skeleton": "skeleton.json",
        "split_protocol": {"train_sessions": ["one"], "test_sessions": []},
        "sessions": {"one": {"split": "train"}},
        "entries": [{"clip_id": "a", "session_id": "one", "split": "test"}],
    }
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="session split"):
        Corpus(path, split="train")
    index["skeleton"] = str(tmp_path / "skeleton.json")
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="relative"):
        Corpus(path, split="train")


def test_checksum_failure(tmp_path):
    (tmp_path / "sample").write_bytes(b"changed")
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  sample\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        check_files(tmp_path)


@pytest.fixture
def release_dir():
    root = Path(os.environ.get("DECKMOTION_DATA_DIR", "dataset"))
    if not (root / "deckmotion-v1/corpus.json").exists():
        pytest.skip("Install the DeckMotion dataset to check released files")
    return root


def test_paired_release(release_dir):
    assert check(release_dir) == {"train": (39, 65, 58168), "test": (4, 7, 5984)}


def test_native_reader(release_dir):
    pytest.importorskip("holomotion")
    pytest.importorskip("torch")
    from deckmotion.datasets.training import PairedHdf5Dataset

    path = release_dir / "deckmotion-v1/corpus.json"
    for split, maximum, count in [("train", 300, 229), ("test", 10000, 7)]:
        reader = PairedHdf5Dataset(path, split=split, max_frame_length=maximum)
        try:
            assert len(reader) == count
            for index in [0, 1, count - 1]:
                window = reader.windows[index]
                sample = reader[index]
                data = sample.tensors
                clip = reader.corpus.by_clip[window.raw_motion_key]
                part = slice(window.start, window.start + window.length)
                np.testing.assert_array_equal(
                    data["ref_dof_pos"], clip.load_robot()["ref_dof_pos"][part]
                )
                platform = clip.load_platform()
                np.testing.assert_array_equal(
                    data["ref_platform_capture_mono_ns"], platform["time_ns"][part]
                )
                valid = data["ref_platform_gimbal_valid"].numpy()
                assert valid[:-1].all() and valid[-1].tolist() == [True, False, False, False]
                np.testing.assert_array_equal(
                    data["ref_platform_gimbal_200hz"].numpy()[valid],
                    platform["gimbal_rad"][part][valid],
                )
        finally:
            reader.close()
