"""Teacher PPO and on-policy student distillation on paired deck windows."""

from contextlib import nullcontext

import torch
from holomotion.src.algo.ppo_tf import PPOTF

from deckmotion.environments.labels import collect_simulator_labels

from .checkpoints import FinalCheckpoint, frozen_teacher
from .distillation import (
    PrivilegedTeacherResidual,
    teacher_action_context,
    teacher_platform_and_load,
    teacher_to_student_kl,
)
from .legs import UpperBodyReferenceMixin


class PolicyHooks:
    """Policy-only additions to the native update in ppo_hooks.patch."""

    labels = None
    optimizer = None

    def __init__(self, actor, residual, *, optimizer=None, beta=None, identity=None):
        self.actor = actor
        self.residual = residual
        self.optimizer = optimizer
        self.beta = beta
        self.identity = identity
        if (optimizer is None) == (beta is None):
            raise ValueError("Choose a teacher optimizer or a student KL weight")
        if beta is not None and beta != 0.1:
            raise ValueError("Student requires fixed beta=0.1")

    def begin_update(self):
        self.kl_sum = 0.0

    def policy_context(self):
        if self.labels is None:
            raise RuntimeError("Missing aligned rollout labels")
        if self.optimizer is not None:
            return teacher_action_context(self.actor, self.residual, self.labels)
        return nullcontext()

    def policy_loss(self, valid, obs, actions, attn_mask, actor_out):
        if self.optimizer is not None:
            # The teacher already applies its residual inside the PPO distribution.
            return 0.0
        with torch.no_grad(), teacher_action_context(self.actor, self.residual, self.labels):
            target = self.actor(
                obs,
                actions=actions,
                mode="sequence_logp",
                attn_mask=attn_mask,
                update_obs_norm=False,
            )
        kl = teacher_to_student_kl(
            target["mu"], target["sigma"], actor_out["mu"], actor_out["sigma"], valid.bool()
        )
        self.kl_sum += float(kl.detach())
        return self.beta * kl

    def metrics(self, updates):
        if self.optimizer is not None:
            return {}
        return {"teacher_kl": self.kl_sum / max(updates, 1)}


class _PairedPPO(FinalCheckpoint, PPOTF):
    """Keep one pre-action label vector per token, outside actor/critic inputs."""

    _LABEL = "_deckmotion_teacher_labels"

    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        if (
            self.is_distributed
            or self.accelerator.mixed_precision != "no"
            or self.config.get("dynamo_backend")
        ):
            raise ValueError("Use one device, eager execution and float32")
        actor = self.accelerator.unwrap_model(self.actor)
        core = actor.actor_module
        if (
            not hasattr(core, "action_mu_head")
            or type(core).__name__ != "ReferenceRoutedGroupedMoETransformerPolicy"
            or getattr(core, "use_checkpointing", False)
            or actor.flat_obs_dim != 1372
            or self.num_actions != 27
        ):
            raise ValueError("Unexpected H1-2 actor architecture")
        self._deckmotion_hooks = self._create_hooks(actor)

    def _build_storage(self, obs_td):
        if obs_td.get(self._LABEL, None) is not None:
            raise ValueError("Privileged label conflicts with native observations")
        self._valid_load_rows = torch.zeros((), device=self.device, dtype=torch.int64)
        template = obs_td.clone(recurse=False)
        template.set(self._LABEL, torch.zeros(self.num_envs, 9, device=self.device))
        return super()._build_storage(template)

    def _rollout_forward(
        self, obs_td, *, actor_mode="sampling", collect_transition=True, track_episode_stats=True
    ):
        hooks = self._deckmotion_hooks
        hooks.labels = teacher_platform_and_load(*collect_simulator_labels(self.env._env)).detach()
        try:
            with hooks.policy_context():
                return super()._rollout_forward(
                    obs_td,
                    actor_mode=actor_mode,
                    collect_transition=collect_transition,
                    track_episode_stats=track_episode_stats,
                )
        finally:
            hooks.labels = None

    def _build_transition(self, obs_td, actor_out, critic_out):
        self.env.feedback.verify_action(obs_td)
        transition = super()._build_transition(obs_td, actor_out, critic_out)
        transition.obs = transition.obs.clone(recurse=False)
        labels = self._deckmotion_hooks.labels
        transition.obs.set(self._LABEL, labels)
        # Count the validity bit once per rollout row, before PPO reuses it across epochs.
        self._valid_load_rows.add_(torch.count_nonzero(labels[:, -1]))
        return transition

    @property
    def valid_load_rows(self) -> int:
        return int(self._valid_load_rows)

    def save(self, path, infos=None):
        # Native PPO writes its final checkpoint before calling _post_training_hook.
        if self.current_learning_iteration + 1 == self.num_learning_iterations:
            total = self.num_envs * self.num_steps_per_env * self.num_learning_iterations
            valid = self.valid_load_rows
            if not 0 < valid <= total:
                raise RuntimeError(f"Invalid foot-load coverage: {valid} valid rows out of {total}")
        return super().save(path, infos)

    def _sequence_batches(self, num_mini_batches, num_epochs):
        for obs, *rest in super()._sequence_batches(num_mini_batches, num_epochs):
            self._deckmotion_hooks.labels = obs.get(self._LABEL)
            try:
                yield (obs.exclude(self._LABEL), *rest)
            finally:
                self._deckmotion_hooks.labels = None


class TeacherPPO(_PairedPPO):
    """Train the base actor and a separate residual with matched rollout labels."""

    def _create_hooks(self, actor):
        cfg = self.config.privileged_teacher
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(self.seed) + 300_000)
            residual = PrivilegedTeacherResidual(hidden_dim=cfg.hidden_dim).to(self.device)
        optimizer = torch.optim.Adam(residual.parameters(), lr=cfg.learning_rate)
        return PolicyHooks(actor, residual, optimizer=optimizer)


class StudentPPO(_PairedPPO):
    """Sample from the student only. Query the frozen teacher during updates."""

    def _create_hooks(self, actor):
        teacher, residual, identity = frozen_teacher(self.config._get_root(), self.device)
        return PolicyHooks(
            teacher, residual, beta=self.config.teacher_distillation.beta, identity=identity
        )


class NoLegTeacherPPO(UpperBodyReferenceMixin, TeacherPPO):
    """Teacher with upper-body reference targets and a pelvis command."""


class NoLegStudentPPO(UpperBodyReferenceMixin, StudentPPO):
    """Student with upper-body reference targets and a pelvis command."""
