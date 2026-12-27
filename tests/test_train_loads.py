"""Check foot-load coverage on native PPO transitions without running Isaac."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("holomotion")
pytest.importorskip("tensordict")
pytest.importorskip("accelerate")

from holomotion.src.algo.ppo import PpoTransition
from tensordict import TensorDict

from deckmotion.algorithms.checkpoints import FinalCheckpoint
from deckmotion.algorithms.distillation import teacher_platform_and_load
from deckmotion.algorithms.ppo import StudentPPO, TeacherPPO


@pytest.mark.parametrize("role", [TeacherPPO, StudentPPO])
@pytest.mark.parametrize("valid", [[False, False], [True, False], [True, True]])
def test_final_checkpoint_requires_valid_loads(role, valid, monkeypatch, tmp_path):
    learner = role.__new__(role)
    learner.device = torch.device("cpu")
    learner.num_steps_per_env = 1
    learner.num_envs = 2
    learner.num_actions = 27
    learner.num_learning_iterations = 2
    learner.command_name = "ref_motion"
    learner.use_aux_state_pred = learner.use_velocity_transition = False
    learner.transition_cls = PpoTransition
    learner.actor = SimpleNamespace(actor_module=SimpleNamespace())
    learner.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    learner.env = SimpleNamespace(feedback=SimpleNamespace(verify_action=lambda obs: None))
    learner._deckmotion_hooks = SimpleNamespace()
    obs = TensorDict({"obs": torch.ones(2, 3)}, batch_size=[2])
    learner.storage = learner._build_storage(obs)
    actor = {key: torch.zeros(2, 27) for key in ("actions", "mu", "sigma")}
    actor["actions_log_prob"] = torch.zeros(2)
    critic = {"values": torch.zeros(2, 1)}

    # First step after reset has no valid contacts. Only the next step can contribute.
    for iteration, mask in enumerate(([False, False], valid)):
        learner.current_learning_iteration = iteration
        labels = teacher_platform_and_load(
            torch.ones(2, 6), torch.full((2, 2), 0.5), torch.tensor(mask)
        )
        learner._deckmotion_hooks.labels = labels
        transition = learner._build_transition(obs, actor, critic)
        assert torch.equal(transition.obs[learner._LABEL], labels)
        assert learner._LABEL not in obs
        if iteration == 0:
            # Native PPO also calls save after its very first iteration.
            learner.save(tmp_path / "model_0.pt")
            assert not list(tmp_path.iterdir())
            assert learner.valid_load_rows == 0
    assert learner.valid_load_rows == sum(valid)

    writes = []
    monkeypatch.setattr(FinalCheckpoint, "save", lambda self, path, infos: writes.append(path))
    if any(valid):
        learner.save("model_1.pt")
        assert writes == ["model_1.pt"]
    else:
        with pytest.raises(RuntimeError, match="0 valid rows out of 4"):
            learner.save("model_1.pt")
        assert not writes
