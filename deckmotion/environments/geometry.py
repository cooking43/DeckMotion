"""Causal pelvis feedback on an uncorrupted H1-2 command.

See docs/training.md for the observation convention.
All positions are in metres, all rotation quaternions are WXYZ. The reference
and measured root must already be in the same world and at the same instant.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from holomotion.src.motion_tracking.link_observation import (
    LinkObservation,
    _safe_quaternion,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
)


@dataclass(frozen=True)
class Feedback:
    actor: LinkObservation
    correction_w: torch.Tensor
    correction_local: torch.Tensor
    measured_quat_wxyz: torch.Tensor
    changed: torch.Tensor


def require(checks: dict[str, torch.Tensor]) -> None:
    """Synchronize device checks once on success."""
    flags = torch.stack([value.all() for value in checks.values()])
    if not bool(flags.all()):
        failed = [key for key, ok in zip(checks, flags.tolist(), strict=True) if not ok]
        raise ValueError("Invalid position feedback: " + ", ".join(failed))


def check_field(name, value, shape, device, dtype=torch.float32):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != dtype
        or value.device != device
    ):
        raise ValueError(f"{name} must be {dtype} {shape} on {device}")


@torch.no_grad()
def inject(
    actor: LinkObservation,
    reference_root_w: torch.Tensor,
    robot_root_w: torch.Tensor,
    measured_quat_wxyz: torch.Tensor,
    *,
    enabled: bool = True,
    source_checks: dict[str, torch.Tensor] | None = None,
) -> Feedback:
    """E' = E + m Rᵀ [reference_xy(t) − robot_xy(t), 0] for pelvis only.

    The adapter checks that pelvis is link 0. E=T is guaranteed there by
    native FK, so this also rejects already-noised or twice-shifted inputs.
    Keeping E for masked cells is safe only after verifying E=T=0 there.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be a bool")
    if not isinstance(actor, LinkObservation) or actor.target_pos.ndim != 4:
        raise ValueError("Expected a batched native H1-2 command")
    batch = actor.target_pos.shape[0]
    if batch <= 0:
        raise ValueError("Empty actor batch")
    dev = actor.target_pos.device
    err = actor.position_error
    for name, value, tail in (
        ("reference_root_w", reference_root_w, (3,)),
        ("robot_root_w", robot_root_w, (3,)),
        ("measured_quat_wxyz", measured_quat_wxyz, (4,)),
        ("target_pos", actor.target_pos, (5, 14, 3)),
        ("position_error", err, (5, 14, 3)),
        ("effective_mask", actor.effective_mask, (5, 14)),
        ("link_mask", actor.link_mask, (14,)),
        ("time_valid", actor.time_valid, (5,)),
        ("time_offsets", actor.time_offsets, (5, 1)),
    ):
        check_field(name, value, (batch, *tail), dev)
    # Match the normalization in build_link_observation, including its
    # fp32 rounding. Never repair a missing/invalid orientation silently.
    q, valid = _safe_quaternion(measured_quat_wxyz)
    vector = torch.zeros_like(reference_root_w)
    vector[:, :2] = reference_root_w[:, :2] - robot_root_w[:, :2]
    local = quat_apply_wxyz(quat_conjugate_wxyz(q), vector)
    mask = actor.effective_mask[:, :, 0].bool()
    before = err[:, :, 0]
    after = torch.where(mask[..., None], before + local[:, None], 0.0) if enabled else before
    offsets = torch.arange(1, 6, dtype=torch.float32, device=dev)
    require(
        {
            **(source_checks or {}),
            "current world reference": torch.isfinite(reference_root_w),
            "current robot position": torch.isfinite(robot_root_w),
            "measured orientation": valid & ((measured_quat_wxyz.norm(dim=-1) - 1.0).abs() < 1e-4),
            "link mask": (actor.link_mask == 0) | (actor.link_mask == 1),
            "time mask": (actor.time_valid == 0) | (actor.time_valid == 1),
            "combined mask": actor.effective_mask
            == actor.time_valid[:, :, None] * actor.link_mask[:, None, :],
            "preview offsets": actor.time_offsets[:, :, 0] == actor.time_valid * offsets,
            "native pelvis FK": before == actor.target_pos[:, :, 0],
            "masked pelvis": mask[..., None] | (before == 0),
            "finite position correction": torch.isfinite(local),
            "finite pelvis error": torch.isfinite(after),
        }
    )
    if enabled:
        updated = err.clone()
        updated[:, :, 0] = after
        actor = replace(actor, position_error=updated)
    return Feedback(actor, vector, local, q, (before != after).any(dim=-1))
