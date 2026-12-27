"""CPU-side checks of simulation helpers and optional released data."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from deckmotion.evaluation.metrics import COMMANDS
from deckmotion.evaluation.simulator import _continuous_clip, end_hold, select_mode


def test_leg_modes():
    meta = {"leg": "full_leg", "link_observation": {"mask": {"mode_candidates": COMMANDS}}}
    assert select_mode(meta, None) == "WholeBody-14"
    meta["leg"] = "no_leg"
    assert select_mode(meta, None) == "UpperBody-Mobile-7"
    with pytest.raises(ValueError, match="Unsupported"):
        select_mode(meta, "WholeBody-14")


def test_continuation_retains_failure_and_restores_hooks():
    manager = SimpleNamespace(terminated=torch.tensor([True]), time_outs=torch.tensor([False]))
    manager.compute = lambda: manager.terminated | manager.time_outs
    reward = SimpleNamespace(compute=lambda: 4)
    sim = SimpleNamespace(termination_manager=manager, reward_manager=reward)
    with _continuous_clip(sim) as events:
        assert not manager.compute().any()
        assert reward.compute() == 4
        assert events == [(True, False)]
        assert not sim.reset_terminated.any()
        assert manager.terminated.all()
    assert manager.compute().all()


def test_test_split_padding():
    data = Path(os.environ.get("DECKMOTION_DATA_DIR", "dataset")) / "deckmotion-v1/corpus.json"
    if not data.is_file():
        pytest.skip("Extract the DeckMotion data archive to check all test clips")
    pytest.importorskip("holomotion.src.training.h5_dataloader")
    from deckmotion.datasets.training import PairedHdf5Dataset

    dataset = PairedHdf5Dataset(data, split="test", max_frame_length=10000)
    try:
        assert len(dataset) == len(dataset.corpus.by_clip) == 7
        for index in range(len(dataset)):
            source = dataset[index]
            padded = end_hold(source)
            assert padded.length == source.length + 5
            assert all(torch.equal(v, padded.tensors[k][:-5]) for k, v in source.tensors.items())
            assert torch.all(
                padded.tensors["ref_dof_pos"][-5:] == source.tensors["ref_dof_pos"][-1]
            )
            assert torch.all(padded.tensors["ref_dof_vel"][-5:] == 0)
            valid = padded.tensors["ref_platform_gimbal_valid"]
            assert valid[: source.length - 1].all() and not valid[-5:].any()
    finally:
        dataset.close()
