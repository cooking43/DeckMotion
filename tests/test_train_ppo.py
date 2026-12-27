"""Run a tiny native PPOTF.update with each policy hook, without Isaac or model files."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("holomotion")
pytest.importorskip("tensordict")
pytest.importorskip("accelerate")

from tensordict import TensorDict
from torch import nn

from deckmotion.algorithms.distillation import PrivilegedTeacherResidual
from deckmotion.algorithms.ppo import PolicyHooks, StudentPPO, TeacherPPO


class TinyActor(nn.Module):
    """Use the real 512-wide action head interface on synthetic features."""

    def __init__(self):
        super().__init__()
        self.actor_module = nn.Module()
        self.actor_module.action_mu_head = nn.Linear(512, 27)
        self.actor_module.layers = []
        self.actor_module.set_collect_routing_stats = lambda x: None
        self.actor_module.apply_dynamic_bias_update_from_stats = lambda: None

    def forward(self, x, *, actions, attn_mask, mode, update_obs_norm):
        assert mode == "sequence_logp" and not update_obs_norm
        assert set(x.keys()) == {"obs"}
        self.calls = (x, actions, attn_mask)
        mu = self.actor_module.action_mu_head(x["obs"])
        return {
            "actions_log_prob": -torch.square(mu - actions).mean(-1, keepdim=True),
            "mu": mu,
            "sigma": torch.ones_like(mu),
            "entropy": torch.zeros_like(mu),
        }


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(512, 1)

    def forward(self, x, *, update_obs_norm):
        assert set(x.keys()) == {"obs"}
        return {"values": self.layer(x["obs"])}


@pytest.mark.parametrize("role", [TeacherPPO, StudentPPO])
def test_update(role):
    torch.manual_seed(31)
    learner = role.__new__(role)
    learner.actor = TinyActor()
    learner.critic = Critic()
    learner.device = torch.device("cpu")
    learner.config = SimpleNamespace(kl_coef=0)
    learner.num_mini_batches = learner.configured_num_mini_batches = 1
    learner.requested_num_mini_batches = learner.num_learning_epochs = 1
    learner.num_steps_per_env = 3
    learner.max_grad_norm = learner.value_loss_coef = learner.distributed_lr_scale_factor = 1.0
    learner.distributed_update_mode = "scalable"
    learner.schedule = "constant"
    learner.clip_param = 0.2
    learner.desired_kl = None
    learner.initial_entropy_coef = learner.aux_action_mean_butterworth_weight = 0.0
    learner.normalize_advantage_per_mini_batch = learner.is_distributed = False
    for flag in (
        "aux_action_mean_butterworth",
        "aux_root_height",
        "aux_router_command_recon",
        "aux_router_future_recon",
        "aux_router_switch_penalty",
        "aux_state_pred",
        "clipped_value_loss",
        "inactive_expert_margin_to_topk",
        "moe_load_balance",
        "router_expert_orthogonal",
        "selected_expert_margin_to_unselected",
    ):
        setattr(learner, "use_" + flag, False)
    learner.actor_optimizer = torch.optim.SGD(learner.actor.parameters(), lr=0.001)
    learner.critic_optimizer = torch.optim.SGD(learner.critic.parameters(), lr=0.001)
    learner.accelerator = SimpleNamespace(
        unwrap_model=lambda m: m,
        autocast=nullcontext,
        backward=lambda v: v.backward(),
        clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
    )
    data = {name: torch.ones(3, 2, 1) for name in ("returns", "advantages", "rewards")}
    data.update({name: torch.zeros(3, 2, 1) for name in ("values", "actions_log_prob", "dones")})
    data.update({name: torch.zeros(3, 2, 27) for name in ("actions", "mu", "sigma")})
    data["obs"] = TensorDict(
        {"obs": torch.randn(3, 2, 512), learner._LABEL: torch.randn(3, 2, 9)}, batch_size=(3, 2)
    )
    learner.storage = SimpleNamespace(data=data, num_envs=2, clear=lambda: None)
    residual = PrivilegedTeacherResidual()
    if role == TeacherPPO:
        learner._deckmotion_hooks = PolicyHooks(
            learner.actor, residual, optimizer=torch.optim.Adam(residual.parameters(), lr=1e-6)
        )
    else:
        teacher = TinyActor().eval().requires_grad_(False)
        residual.eval().requires_grad_(False)
        learner._deckmotion_hooks = PolicyHooks(teacher, residual, beta=0.1)
    metrics = learner.update()
    if role == TeacherPPO:
        assert residual.layers[2].weight.count_nonzero() > 0
    else:
        assert metrics["teacher_kl"] > 0
        assert all(a is b for a, b in zip(teacher.calls, learner.actor.calls, strict=True))
        assert all(p.grad is None for p in teacher.parameters())
        assert all(p.grad is None for p in residual.parameters())
    assert learner._deckmotion_hooks.labels is None
