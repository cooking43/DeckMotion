"""Read paired 200 Hz deck targets from HoloMotion's selected cache rows.

This module is independent of Isaac and performs no hardware I/O. At 50 Hz the
native command supplies one (clip, frame) per environment. Each control frame
contains four aligned 5 ms targets, indexed by the substep 0..3.
"""

from __future__ import annotations

import torch


def paired_window_end(env):
    """Reset after the last frame with future references, before reassignment.

    Isaac computes terminations after physics but before advancing the command.
    Thus the current frame is the one whose four platform targets just ran.
    """
    command = env.command_manager.get_term("ref_motion")
    lengths = command._motion_cache.lengths_for_indices(command._clip_indices)
    future = int(command.cfg.n_fut_frames)
    if future < 1:
        raise ValueError("A paired platform window requires at least one future frame")
    last = lengths - 1 - future
    if torch.any(last < 0):
        raise ValueError("Selected paired window cannot supply its future reference")
    return command._frame_indices >= last


def gather_platform_substep(cache, clip_indices, frame_indices, substep):
    """Return deck target and native-normalized base pose for each environment.

    Indices address the current native cache. Unlike the upstream gather helper,
    this function refuses out-of-range frames instead of clamping them. The
    platform validity mask also refuses the padded part of a clip's last frame.
    """
    if type(substep) is not int or not 0 <= substep < 4:
        raise ValueError("Expected one of four platform physics substeps")
    if (
        not isinstance(clip_indices, torch.Tensor)
        or not isinstance(frame_indices, torch.Tensor)
        or clip_indices.ndim != 1
        or frame_indices.shape != clip_indices.shape
        or clip_indices.dtype != torch.long
        or frame_indices.dtype != torch.long
        or clip_indices.device != frame_indices.device
        or clip_indices.numel() == 0
    ):
        raise ValueError("Expected nonempty matching integer clip and frame indices")
    lengths = cache.current_batch.lengths
    clips = clip_indices.to(lengths.device)
    frames = frame_indices.to(lengths.device)
    if torch.any(clips < 0) or torch.any(clips >= len(lengths)):
        raise ValueError("Clip index is outside the current cache")
    if torch.any(frames < 0) or torch.any(frames >= lengths[clips]):
        raise ValueError("Reference frame is outside the selected clip")

    def gather(name):
        return cache.gather_tensor(
            name, clip_indices=clip_indices, frame_indices=frame_indices, n_future_frames=0
        )[:, 0]

    target = gather("ref_platform_gimbal_200hz")
    valid = gather("ref_platform_gimbal_valid")
    position = gather("ref_platform_base_pos_xyz")
    quaternion = gather("ref_platform_base_quat_xyzw")
    count = clip_indices.numel()
    if (
        target.shape != (count, 4, 2)
        or valid.shape != (count, 4)
        or valid.dtype != torch.bool
        or position.shape != (count, 3)
        or quaternion.shape != (count, 4)
    ):
        raise ValueError("Platform cache fields have an unexpected shape or dtype")
    selected = target[:, substep]
    if (
        not bool(valid[:, substep].all())
        or not torch.isfinite(selected).all()
        or not torch.isfinite(position).all()
        or not torch.isfinite(quaternion).all()
        or not torch.allclose(
            quaternion.norm(dim=-1), torch.ones_like(quaternion[:, 0]), atol=1e-5, rtol=0
        )
    ):
        raise ValueError("Invalid, padded, or nonfinite platform target or base pose")
    return selected, position, quaternion


def gather_platform_reset(cache, clip_indices, frame_indices, *, physics_dt=0.005):
    """Get pose and forward-difference joint rate at the selected reset frame.

    The 5 ms forward difference is only an initialization estimate derived
    from adjacent measured-orientation targets. Actual simulator tracking and
    contact consistency still require an Isaac check.
    """
    if not isinstance(physics_dt, (int, float)) or abs(float(physics_dt) - 0.005) > 1e-12:
        raise ValueError("Paired platform targets require a 5 ms physics step")
    initial, position, quaternion = gather_platform_substep(cache, clip_indices, frame_indices, 0)
    following, next_position, next_quaternion = gather_platform_substep(
        cache, clip_indices, frame_indices, 1
    )
    if not torch.equal(position, next_position) or not torch.equal(quaternion, next_quaternion):
        raise ValueError("Platform base pose changed within one reference frame")
    return initial, (following - initial) / float(physics_dt), position, quaternion
