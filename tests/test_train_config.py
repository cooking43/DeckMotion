"""Check public config composition and the teacher-to-student bundle boundary."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("holomotion")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")

from hydra.utils import get_class
from omegaconf import OmegaConf
from safetensors.torch import save_model

from deckmotion.algorithms.checkpoints import FinalCheckpoint, check_teacher
from deckmotion.algorithms.config import build_config
from deckmotion.algorithms.distillation import PrivilegedTeacherResidual


@pytest.fixture
def corpus():
    path = Path(os.environ.get("DECKMOTION_DATA_DIR", "dataset")) / "deckmotion-v1/corpus.json"
    if not path.is_file():
        pytest.skip("Install the public dataset for the training config checks")
    return path


@pytest.mark.parametrize("leg", ["full_leg", "no_leg"])
def test_training_contract(corpus, leg, tmp_path):
    common = {"leg": leg, "seed": 20260912, "corpus": corpus, "output": tmp_path}
    teacher = build_config(role="teacher", **common)
    with pytest.raises(ValueError, match="Invalid role"):
        build_config(role="other", **common)
    assert teacher.env.config.position_feedback
    assert teacher.env.config.paired.leg_initialization == (
        "nominal" if leg == "no_leg" else "reference"
    )
    assert teacher.env.config.paired.split == "train"
    assert teacher.env.config.num_envs == 192
    assert teacher.algo.config.num_steps_per_env == 32
    assert teacher.algo.config.num_learning_iterations == 512
    assert teacher.algo.config.privileged_teacher.hidden_dim == 128
    assert teacher.robot.motion.failure_replay.enabled
    assert len(teacher.robot.motion.train_hdf5_roots) == 65

    # Exercise the real compact save/load path with tiny model files.
    def save(module, folder):
        Path(folder).mkdir()
        save_model(module, Path(folder) / "model.safetensors")

    writer = FinalCheckpoint()
    writer.actor, writer.critic = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)
    writer.config = teacher.algo.config
    writer.num_learning_iterations = 512
    writer.current_learning_iteration = 511
    writer.accelerator = SimpleNamespace(save_model=save)
    writer.num_actions = 27
    writer._deckmotion_hooks = SimpleNamespace(residual=PrivilegedTeacherResidual())
    checkpoint = tmp_path / "model_511.pt"
    writer.save(checkpoint)

    student = build_config(role="student", teacher=checkpoint, **common)
    for cfg in (teacher, student):
        assert cfg.env.config.position_feedback
        OmegaConf.to_container(cfg, resolve=True)
        assert issubclass(get_class(cfg.algo._target_), FinalCheckpoint)
        assert cfg.rewards == teacher.rewards
    assert student.algo.config.teacher_distillation.beta == 0.1
    assert check_teacher(student)[0] == tmp_path / "model_511/actor"
    student.algo.config.deckmotion.seed += 1
    with pytest.raises(ValueError, match="seed"):
        check_teacher(student)


def test_initial_reward_provenance():
    import json

    from scripts.train import initial_rewards

    def tracking_term():
        return 1.0

    manager = SimpleNamespace(
        active_terms=["tracking"],
        get_term_cfg=lambda name: SimpleNamespace(
            weight=0.5, params={"scale": 2.0}, func=tracking_term
        ),
    )
    entry = json.loads(json.dumps(initial_rewards(manager)))["tracking"]
    assert entry["weight"] == 0.5
    assert entry["params"] == {"scale": 2.0}
    assert entry["implementation"].endswith(".tracking_term")
    assert len(entry["source_sha256"]) == 64
