"""Join HoloMotion's CPU forward kinematics to the matching platform window."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import holoretarget
import numpy as np
import torch
from holomotion.src.training.h5_dataloader import (
    Hdf5RootDofDataset,
    MotionWindow,
    normalize_hdf5_root_entries,
)
from holoretarget.schema import get_robot_schema
from scipy.spatial.transform import Rotation

from .corpus import Clip, Corpus, window_intervals


def _platform_window(clip: Clip, robot, start: int, length: int):
    """Apply the robot's world normalization to the deck, preserving local angles."""
    end = start + length
    data = clip.load_platform()
    times = data["time_ns"][start:end]
    if not np.array_equal(times, (clip.start_frame + np.arange(start, end)) * 20_000_000):
        raise ValueError(f"Inconsistent platform clock for {clip.clip_key}")
    targets = data["gimbal_rad"][start:end]
    valid = data["valid"][start:end]
    if (
        targets.shape != (length, 4, 2)
        or not np.isfinite(targets).all()
        or valid.shape != (length, 4)
        or valid.dtype != np.bool_
        or not valid[:-1].all()
        or not valid[-1, 0]
    ):
        raise ValueError(f"Missing physics targets for {clip.clip_key}")
    # Even an interior crop ends at an exact 50 Hz sample. Never use data
    # from the next window to complete the last three substeps.
    valid[-1, 1:] = False
    targets[-1, 1:] = targets[-1, 0]

    # HoloMotion first subtracts the initial horizontal root translation,
    # then removes its yaw. The deck center was at the session origin.
    x, y, z, w = robot["ref_root_rot"][start].astype(np.float64)
    yaw = np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
    inverse_heading = Rotation.from_euler("z", -yaw)
    position = robot["ref_root_pos"][start].astype(np.float64)
    position[2] = 0
    base_position = inverse_heading.apply(-position)
    base = inverse_heading * Rotation.from_quat(clip.world_from_base_xyzw)
    deck = base * Rotation.from_quat(data["deck_in_base_xyzw"][start:end])
    return {
        "ref_platform_gimbal_200hz": torch.from_numpy(targets),
        "ref_platform_gimbal_valid": torch.from_numpy(valid),
        "ref_platform_base_pos_xyz": torch.from_numpy(
            np.tile(base_position, (length, 1)).astype(np.float32)
        ),
        "ref_platform_base_quat_xyzw": torch.from_numpy(
            np.tile(base.as_quat(), (length, 1)).astype(np.float32)
        ),
        "ref_platform_deck_quat_xyzw": torch.from_numpy(deck.as_quat().astype(np.float32)),
        # HoloMotion's key name is retained. Times are relative to session frame zero.
        "ref_platform_capture_mono_ns": torch.from_numpy(times),
    }


class PairedHdf5Dataset(Hdf5RootDofDataset):
    """The default configuration yields the 229 training windows in release order."""

    def __init__(self, corpus_manifest, *, split, max_frame_length=300, min_window_length=50):
        self.corpus = Corpus(corpus_manifest, split=split)
        urdf = Path(holoretarget.__file__).parent / "assets/unitree_h1_2/h1_2_handless.urdf"
        super().__init__(
            manifest_path=self.corpus.manifests,
            max_frame_length=max_frame_length,
            min_window_length=min_window_length,
            fk_robot_file_path=str(urdf),
            expected_dof_names=get_robot_schema("unitree_h1_2").dof_names,
        )

    def _enumerate_windows(self):
        windows = []
        for key, meta in self.clips.items():
            intervals = window_intervals(
                meta["length"], self.max_frame_length, self.min_window_length
            )
            for index, (start, end) in enumerate(intervals):
                length = end - start
                windows.append(
                    MotionWindow(
                        motion_key=f"{key}__start_{start}_len_{length}",
                        shard_index=meta["shard"],
                        start=start,
                        length=length,
                        raw_motion_key=key,
                        window_index=index,
                    )
                )
        if self.corpus.split == "train" and (
            self.max_frame_length,
            self.min_window_length,
        ) == (300, 50):
            expected = json.loads(self.corpus.training_windows.read_text())
            actual = [
                {"clip": w.raw_motion_key, "start": w.start, "length": w.length} for w in windows
            ]
            if actual != expected:
                raise ValueError("Training windows differ from the released index")
        return windows

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        window = self.windows[index]
        clip = self.corpus.by_clip[sample.raw_motion_key]
        robot = self._get_shard_handle(window.shard_index)
        sample.tensors.update(_platform_window(clip, robot, window.start, window.length))
        return sample


def paired_training_builder(corpus_manifest, *, split="train"):
    """Construct the native command's dataset tuple for a single split."""

    def build(
        *,
        motion_cfg,
        max_frame_length,
        min_window_length,
        world_frame_normalization=True,
        handpicked_motion_names=None,
        excluded_motion_names=None,
        allowed_prefixes=None,
    ):
        if motion_cfg.get("backend") != "hdf5_v2" or not world_frame_normalization:
            raise ValueError("DeckMotion requires normalized hdf5_v2 motion")
        if handpicked_motion_names or excluded_motion_names:
            raise ValueError("Select motions through the session split")
        if allowed_prefixes is not None and "ref_" not in allowed_prefixes:
            raise ValueError("The motion cache must retain reference fields")
        dofs = get_robot_schema("unitree_h1_2").dof_names
        if list(motion_cfg.get("dof_names", ())) != list(dofs):
            raise ValueError("H1-2 joint order mismatch")
        roots, _ = normalize_hdf5_root_entries(
            motion_cfg.get("train_hdf5_roots") or motion_cfg.get("hdf5_root")
        )
        validation, _ = normalize_hdf5_root_entries(
            motion_cfg.get("val_hdf5_roots") or motion_cfg.get("val_hdf5_root")
        )
        if validation and validation != roots:
            raise ValueError("This dataset has no validation split")
        dataset = PairedHdf5Dataset(
            corpus_manifest,
            split=split,
            max_frame_length=max_frame_length,
            min_window_length=min_window_length,
        )
        if [
            str((Path(root) / "manifest.json").resolve()) for root in roots
        ] != dataset.corpus.manifests:
            dataset.close()
            raise ValueError("HDF5 root order differs from the selected split")
        return (
            dataset,
            None,
            {"stage_on_swap_only": bool(motion_cfg.get("stage_on_swap_only", True))},
        )

    return build


@contextmanager
def scoped_paired_builder(command_module, corpus_manifest, *, split="train"):
    """Use during serialized motion-command initialization in one process."""
    original = command_module.build_motion_datasets_from_cfg
    replacement = paired_training_builder(corpus_manifest, split=split)
    command_module.build_motion_datasets_from_cfg = replacement
    try:
        yield replacement
    finally:
        command_module.build_motion_datasets_from_cfg = original
