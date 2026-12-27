"""Training-only privileged mean correction and diagonal Gaussian forward KL."""

from contextlib import contextmanager

import torch
from torch import nn


def teacher_platform_and_load(platform, fractions, valid):
    """Pack [normal, angular velocity, left/right loads, validity] without imputation."""
    if (
        platform.ndim != 2
        or platform.shape[-1] != 6
        or fractions.shape != (len(platform), 2)
        or valid.shape != (len(platform),)
        or valid.dtype != torch.bool
    ):
        raise ValueError("Expected platform [B,6], load [B,2] and boolean validity [B]")
    if fractions.device != platform.device or valid.device != platform.device:
        raise ValueError("Teacher target tensors must share a device")
    if not torch.isfinite(platform).all() or not torch.isfinite(fractions).all():
        raise ValueError("Teacher target tensors must be finite")
    selected = fractions[valid]
    if selected.numel() and (
        torch.any(selected < 0)
        or not torch.allclose(selected.sum(-1), torch.ones_like(selected[:, 0]), atol=1e-5, rtol=0)
    ):
        raise ValueError("Valid load fractions must sum to one")
    masked = torch.where(valid[:, None], fractions, torch.zeros_like(fractions))
    return torch.cat((platform, masked, valid.to(platform.dtype)[:, None]), dim=-1)


class PrivilegedTeacherResidual(nn.Module):
    def __init__(self, feature_dim=512, privileged_dim=9, action_dim=27, hidden_dim=128):
        super().__init__()
        if min(feature_dim, privileged_dim, action_dim, hidden_dim) <= 0:
            raise ValueError("Teacher dimensions must be positive")
        self.feature_dim = int(feature_dim)
        self.privileged_dim = int(privileged_dim)
        self.action_dim = int(action_dim)
        self.layers = nn.Sequential(
            nn.Linear(feature_dim + privileged_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, mean, features, privileged):
        if (
            features.ndim < 2
            or features.shape[-1] != self.feature_dim
            or mean.shape != (*features.shape[:-1], self.action_dim)
            or privileged.shape != (*features.shape[:-1], self.privileged_dim)
        ):
            raise ValueError(
                "Teacher mean, features and privileged inputs must have matching batch axes"
            )
        if mean.device != features.device or privileged.device != features.device:
            raise ValueError("Teacher inputs must share a device")
        if not all(torch.isfinite(t).all() for t in (mean, features, privileged)):
            raise ValueError("Teacher inputs must be finite")
        return mean + self.layers(torch.cat((features, privileged), dim=-1))


@contextmanager
def teacher_action_context(actor, residual, privileged):
    """Apply privileged mean correction for precisely one actor forward call."""
    calls = []

    def add_residual(_module, inputs, mean):
        calls.append(1)
        return residual(mean, inputs[0], privileged)

    handle = actor.actor_module.action_mu_head.register_forward_hook(add_residual)
    try:
        yield
    finally:
        handle.remove()
    if len(calls) != 1:
        raise ValueError("Expected exactly one native action-head call")


def teacher_to_student_kl(teacher_mu, teacher_sigma, student_mu, student_sigma, valid):
    """Mean KL(N_teacher || N_student) over valid tokens; detach the teacher."""
    if (
        teacher_mu.ndim < 2
        or teacher_mu.shape != teacher_sigma.shape
        or teacher_mu.shape != student_mu.shape
        or teacher_mu.shape != student_sigma.shape
        or valid.shape != teacher_mu.shape[:-1]
        or valid.dtype != torch.bool
    ):
        raise ValueError(
            "Expected matching [..., action] Gaussian parameters and boolean token mask"
        )
    if any(
        t.device != student_mu.device for t in (teacher_mu, teacher_sigma, student_sigma, valid)
    ):
        raise ValueError("All Gaussian parameters and the mask must share a device")
    if not bool(valid.any()):
        # Preserve a differentiable zero without reading masked padding: NaN * 0
        # would otherwise poison an entirely invalid minibatch.
        return student_mu.reshape(-1)[:0].sum() + student_sigma.reshape(-1)[:0].sum()
    tm, ts = teacher_mu.detach()[valid], teacher_sigma.detach()[valid]
    sm, ss = student_mu[valid], student_sigma[valid]
    if (
        not all(torch.isfinite(t).all() for t in (tm, ts, sm, ss))
        or torch.any(ts <= 0)
        or torch.any(ss <= 0)
    ):
        raise ValueError(
            "Valid-token Gaussian parameters must be finite with positive standard deviations"
        )
    terms = torch.log(ss / ts) + (ts.square() + (tm - sm).square()) / (2 * ss.square()) - 0.5
    return terms.sum(dim=-1).mean()
