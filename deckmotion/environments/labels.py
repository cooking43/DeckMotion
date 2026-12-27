"""Training-only deck-normal load labels from filtered simulator contacts.

Isaac Lab's ContactSensorData.net_forces_w is the *net normal* contact force,
including all collision partners; force_matrix_w is contact-partner filtered
when explicitly configured. See the installed Isaac Lab contact_sensor_data.py.
These labels require the caller to independently verify that each reported
force is restricted to the deck. They are not pressure centers, friction forces
or real-robot measurements, and must not be added to the deployed actor input.
"""

from __future__ import annotations

import math

import torch


def platform_motion_targets(deck_quat_wxyz, deck_omega_w, body_quat_wxyz):
    """Deck normal and angular velocity expressed in the robot body frame.

    With q mapping local -> world, n_W = R_WD e_z, n_B = R_WB.T n_W and
    omega_B = R_WB.T omega_W. Angular velocity is a vector, not a quaternion.
    """
    if (
        deck_quat_wxyz.ndim != 2
        or deck_quat_wxyz.shape[-1] != 4
        or body_quat_wxyz.shape != deck_quat_wxyz.shape
        or deck_omega_w.shape != (len(deck_quat_wxyz), 3)
    ):
        raise ValueError("Expected deck/body wxyz [B,4] and deck omega [B,3]")
    if (
        deck_quat_wxyz.device != deck_omega_w.device
        or deck_quat_wxyz.device != body_quat_wxyz.device
    ):
        raise ValueError("Platform targets must share one device")
    for quat in (deck_quat_wxyz, body_quat_wxyz):
        if not torch.isfinite(quat).all() or torch.any(
            torch.abs(torch.linalg.vector_norm(quat, dim=-1) - 1) > 1e-5
        ):
            raise ValueError("Platform/body orientation must be finite unit quaternions")
    if not torch.isfinite(deck_omega_w).all():
        raise ValueError("Platform angular velocity must be finite")
    w, x, y, z = deck_quat_wxyz.unbind(dim=-1)
    normal_w = torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1
    )
    body_w = body_quat_wxyz[:, :1]
    body_v = body_quat_wxyz[:, 1:]

    def rotate_inverse(vector):
        cross = torch.linalg.cross(body_v, vector, dim=-1)
        return vector - 2 * body_w * cross + 2 * torch.linalg.cross(body_v, cross, dim=-1)

    return rotate_inverse(normal_w), rotate_inverse(deck_omega_w)


def deck_normal_loads(force_w, deck_quat_wxyz, *, deck_pair_verified, min_total_n=5.0):
    """Return per-foot normal loads, load fractions, and valid sample mask.

    F=[batch, left/right, xyz] acts on the feet in world frame. q=[batch,4]
    maps deck-frame vectors to world-frame vectors, with deck +Z as its normal.
    Fractions are undefined with small total force or unverified contact pairs;
    those rows return zero fractions *and* valid=False and must be masked out.
    """
    if (
        force_w.ndim != 3
        or force_w.shape[1:] != (2, 3)
        or deck_quat_wxyz.shape != (force_w.shape[0], 4)
        or deck_pair_verified.shape != (force_w.shape[0], 2)
        or deck_pair_verified.dtype != torch.bool
    ):
        raise ValueError("Expected forces [B,2,3], wxyz [B,4], verified [B,2]")
    if force_w.device != deck_quat_wxyz.device or force_w.device != deck_pair_verified.device:
        raise ValueError("Forces, orientations and validity masks must share a device")
    if not math.isfinite(min_total_n) or min_total_n <= 0:
        raise ValueError("min_total_n must be positive")
    norms = torch.linalg.vector_norm(deck_quat_wxyz, dim=-1)
    if not torch.isfinite(force_w).all() or not torch.isfinite(deck_quat_wxyz).all():
        raise ValueError("Force and quaternion inputs must be finite")
    if torch.any(torch.abs(norms - 1) > 1e-5):
        raise ValueError("Deck orientation must be a unit quaternion")
    w, x, y, z = deck_quat_wxyz.unbind(dim=-1)
    normal = torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1
    )
    loads = (force_w * normal[:, None, :]).sum(dim=-1).clamp(min=0)
    total = loads.sum(dim=-1)
    valid = deck_pair_verified.all(dim=-1) & (total > min_total_n)
    fractions = torch.where(
        valid[:, None], loads / total.clamp(min=min_total_n)[:, None], torch.zeros_like(loads)
    )
    return loads, fractions, valid


def paired_foot_force_matrices(left, right):
    """Extract [B,2,3] from two one-body, one-filter Isaac force matrices.

    Shapes alone do not verify the collision partner: the caller must validate
    each sensor's configured filter path and preserve that provenance. The
    scene integration and cross-environment isolation still require testing.
    """
    if (
        left.ndim != 4
        or left.shape[1:] != (1, 1, 3)
        or right.shape != left.shape
        or left.device != right.device
    ):
        raise ValueError("Expected two [environments,1,1,3] filtered force matrices")
    return torch.stack((left[:, 0, 0, :], right[:, 0, 0, :]), dim=1)


def collect_simulator_labels(env):
    """Snapshot just before the policy step, masking stale post-reset forces."""
    ticks = getattr(env, "_platform_ticks", None)
    start_tick = getattr(env, "paired_start_tick", None)
    if (
        not isinstance(ticks, torch.Tensor)
        or ticks.ndim != 1
        or ticks.dtype != torch.int64
        or type(start_tick) is not int
        or start_tick < 0
        or torch.any(ticks < start_tick)
    ):
        raise ValueError("Paired physics clocks are required to mask first-reset contact labels")
    scene = env.scene
    platform = scene["platform"]
    deck_id = platform.body_names.index("deck")
    deck_quat = platform.data.body_link_quat_w[:, deck_id]
    deck_omega = platform.data.body_link_ang_vel_w[:, deck_id]
    body_quat = scene["robot"].data.root_quat_w
    normal, omega = platform_motion_targets(deck_quat, deck_omega, body_quat)
    matrices = []
    for side in ("left", "right"):
        sensor = scene.sensors[f"deck_contact_{side}"]
        expected_body = f"{side}_ankle_roll_link"
        if list(sensor.body_names) != [expected_body]:
            raise ValueError(f"Unexpected {side} contact sensor body")
        filters = sensor.cfg.filter_prim_paths_expr
        if len(filters) != 1 or not filters[0].endswith("/Platform/deck"):
            raise ValueError(f"Unexpected {side} contact sensor filter")
        matrices.append(sensor.data.force_matrix_w)
    forces = paired_foot_force_matrices(*matrices)
    if ticks.shape != (forces.shape[0],) or ticks.device != forces.device:
        raise ValueError("Paired clock and contact environments differ")
    # SensorBase.reset marks the buffer outdated. The first lazy PhysX read
    # may return the previous episode's force until physics has stepped.
    # _platform_ticks is reset to paired_start_tick per environment and is
    # incremented only after an actual physics step in PlatformManagerEnv.
    fresh = ticks > start_tick
    forces = torch.where(fresh[:, None, None], forces, torch.zeros_like(forces))
    verified = fresh[:, None].expand(-1, 2)
    _, fractions, valid = deck_normal_loads(forces, deck_quat, deck_pair_verified=verified)
    return torch.cat((normal, omega), dim=-1), fractions, valid
