"""Instance-scoped feedback below the native feature-noise wrapper."""

from __future__ import annotations

import weakref

import torch
from holomotion.src.motion_tracking.link_actor_packing import (
    LINK_CURRENT_TERMS,
    link_actor_atomic_terms,
    link_actor_layout,
)
from holomotion.src.motion_tracking.link_command_state import (
    LinkCommandObservationAdapter,
    root_orientation_from_gravity,
)
from holomotion.src.motion_tracking.link_feature_noise import (
    FeatureNoiseLinkAdapter,
)
from holomotion.src.motion_tracking.link_mode_mask import ModeMaskLinkAdapter
from holomotion.src.motion_tracking.link_observation import (
    DEFAULT_COMMAND_LINK_NAMES,
)

from .geometry import (
    check_field,
    inject,
    require,
)


def _layers(command):
    outer = command._link_observation_adapter
    mode = outer.base if type(outer) is FeatureNoiseLinkAdapter else outer
    if (
        type(mode) is not ModeMaskLinkAdapter
        or type(mode.base) is not LinkCommandObservationAdapter
    ):
        raise TypeError("Expected optional feature noise, mode mask and native links")
    base = mode.base
    if any(layer.command is not command for layer in (outer, mode, base)):
        raise ValueError("Mixed reference command adapters")
    return outer, base


def _invalidate(base):
    base.invalidate()
    cache = getattr(base.command, "_reference_observation_cache", None)
    if cache is not None:
        cache.pop("link_feature_noise_snapshot", None)


def _layout(sim):
    command = sim.command_manager.get_term("ref_motion")
    outer, base = _layers(command)
    layout = link_actor_layout(base.config)
    if (
        command._env is not sim
        or command.robot is not sim.scene["robot"]
        or command.num_envs != sim.num_envs
        or sim.num_envs <= 0
        or tuple(sim.action_manager.action.shape) != (sim.num_envs, 27)
        or tuple(base.link_names) != DEFAULT_COMMAND_LINK_NAMES
        or base.root_link_index != 0
        or not base.include_error_terms
        or tuple(base.actor_frame_offsets) != (1, 2, 3, 4, 5)
        or layout["actor_dim"] != 1372
        or layout["dof_count"] != 27
        or base.fk.num_dof != 27
        or base.fk.body_names[0] != "pelvis"
        or float(command.cfg.target_fps) != 50.0
        or int(command.cfg.n_fut_frames) != 5
    ):
        raise ValueError("Unexpected H1-2 robot, root, preview or actor schema")
    if "snapshot" in vars(base):
        raise RuntimeError("A native snapshot hook is already installed")
    return outer, base, layout


def _snapshot_inputs(base, native):
    command = base.command
    data = command.robot.data
    size = command.num_envs
    device = native["actor"].target_pos.device
    current, valid = base._gather("root_pos", (0,))
    reference = command.get_ref_motion_root_global_pos_cur()
    origins = command._env.scene.env_origins
    robot = data.root_pos_w
    orientation = data.root_quat_w
    gravity = native["actor_state"]["projected_gravity"]
    for name, tensor, shape in (
        ("current root", current, (size, 1, 3)),
        ("current world reference", reference, (size, 3)),
        ("environment origins", origins, (size, 3)),
        ("current robot position", robot, (size, 3)),
        ("current robot orientation", orientation, (size, 4)),
        ("projected gravity", gravity, (size, 3)),
    ):
        check_field(name, tensor, shape, device)
    check_field("reference validity", valid, (size, 1), device, torch.bool)
    for name in ("_clip_indices", "_frame_indices", "_start_frame_indices"):
        check_field(name, getattr(command, name), (size,), device, torch.long)
    # Reuse the exact proprioceptive sample used by native FK; no new RNG.
    measured = root_orientation_from_gravity(orientation, gravity)
    checks = {
        "valid current frame": valid,
        "current reference plus origin": current[:, 0] + origins == reference,
        "robot orientation": (orientation.norm(dim=-1) - 1.0).abs() < 1e-3,
        "measured gravity": torch.isfinite(gravity.norm(dim=-1)) & (gravity.norm(dim=-1) > 1e-6),
        "requested pelvis": base.link_mask[:, 0] == native["actor"].link_mask[:, 0],
    }
    return reference, robot, orientation, measured, checks


def _actor_terms(snapshot):
    state = snapshot["actor_state"]
    return {
        "actor_projected_gravity": state["projected_gravity"],
        "actor_rel_robot_root_ang_vel": state["root_ang_vel"],
        "actor_dof_pos": state["dof_pos"],
        "actor_dof_vel": state["dof_vel"],
        "actor_last_action": state["last_action"],
        **link_actor_atomic_terms(snapshot["actor"]),
    }


def _compare_terms(obs, snapshot, layout, batch):
    actual, expected = [], []
    group = obs["unified"]
    terms = _actor_terms(snapshot)
    for name in layout["atomic_terms"]:
        value = group[name]
        source = terms[name]
        shape = (batch, *layout["term_shapes"][name])
        # The Isaac history axis exists for the eight current terms only.
        if name in LINK_CURRENT_TERMS and value.shape == (
            batch,
            1,
            *shape[1:],
        ):
            value = value[:, 0]
        check_field(name, value, shape, source.device)
        check_field("snapshot " + name, source, shape, source.device)
        actual.append(value.flatten(1))
        expected.append(source.flatten(1))
    return torch.cat(actual, dim=1) == torch.cat(expected, dim=1)


class ObservationAudit:
    """Lifecycle and evidence for one simulation instance."""

    def __init__(self, sim, enabled):
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        outer, base, self._layout = _layout(sim)
        self._outer = weakref.ref(outer)
        self._base = weakref.ref(base)
        self._enabled = enabled
        self._batch = int(sim.num_envs)
        self._noise = type(outer) is FeatureNoiseLinkAdapter
        self._closed = False
        self._last = self._sample = self._changed = None
        self._first = self._final = None
        self._snapshots = self._actions = self._last_verified = 0
        self._stats = torch.zeros(6, dtype=torch.long, device=base.link_mask.device)

        def new_snapshot():
            return self._snapshot()

        self._hook = new_snapshot
        _invalidate(base)
        base.snapshot = self._hook

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    def _check(self):
        base = self._base()
        if (
            self._closed
            or base is None
            or base.command._link_observation_adapter is not self._outer()
            or _layers(base.command)[1] is not base
            or vars(base).get("snapshot") is not self._hook
        ):
            raise RuntimeError("Position feedback observation chain changed or closed")
        return base

    @torch.no_grad()
    def _snapshot(self):
        base = self._check()
        native = LinkCommandObservationAdapter.snapshot(base)
        # Every current/future term accesses this method. Shift exactly once.
        if native is self._last:
            return native
        try:
            return self._transform(base, native)
        except BaseException:
            _invalidate(base)
            raise

    def _transform(self, base, native):
        command = base.command
        reference, robot, orientation, measured, checks = _snapshot_inputs(base, native)
        feedback = inject(
            native["actor"],
            reference,
            robot,
            measured,
            enabled=self._enabled,
            source_checks=checks,
        )
        actor = feedback.actor
        mask = actor.effective_mask[:, :, 0]
        result = dict(native, actor=actor)
        self._sample = {
            "frame": command._frame_indices.clone(),
            "clip": command._clip_indices.clone(),
            "start": command._start_frame_indices.clone(),
            "robot_root_w": robot.clone(),
            "robot_quat_wxyz": orientation.clone(),
            "reference_root_w": reference.clone(),
            "measured_quat_wxyz": feedback.measured_quat_wxyz,
            "correction_w": feedback.correction_w,
            "correction_local": feedback.correction_local,
            "pelvis_mask": mask,
            "pelvis_before": native["actor"].position_error[:, :, 0],
            "pelvis_after": actor.position_error[:, :, 0],
        }
        self._generation = int(command._motion_cache.swap_index)
        self._batch_id = id(command._motion_cache.current_batch)
        self._changed = feedback.changed
        self._stats[:3] += torch.stack(
            [
                mask.bool().any(dim=-1).sum(),
                mask.bool().sum(),
                feedback.changed.sum(),
            ]
        )
        self._snapshots += 1
        self._last = result
        command._reference_observation_cache["link_snapshot"] = result
        if self._first is None:
            self._first = self._record()
        return result

    def _record(self, actor=None, future_mask=None):
        row = {name: value[0].tolist() for name, value in self._sample.items()}
        row.update(
            enabled=self._enabled,
            generation=self._generation,
            snapshot=self._snapshots,
        )
        if actor is not None:
            row["pelvis_input"] = actor.position_error[0, :, 0].tolist()
            row["pelvis_target_input"] = actor.target_pos[0, :, 0].tolist()
            row["future_mask"] = future_mask[0].tolist()
        return row

    @torch.no_grad()
    def _verify(self, obs):
        base = self._check()
        command = base.command
        sim = command._env
        current = command._reference_observation_cache
        sample = self._sample
        if (
            self._last is None
            or current.get("link_snapshot") is not self._last
            or int(command._motion_cache.swap_index) != self._generation
            or id(command._motion_cache.current_batch) != self._batch_id
            or sim._paired_cache_generation != self._generation
            or sim.command_manager.get_term("ref_motion") is not command
            or command.robot is not sim.scene["robot"]
        ):
            raise RuntimeError("Missing or stale pre-action feedback snapshot")
        if self._last_verified == self._snapshots:
            raise RuntimeError("Duplicate action for this observation")
        # Do not call outer.snapshot() here. A missing post-noise copy must
        # fail, rather than triggering another sample or consuming randomness.
        snapshot = self._last
        if self._noise:
            saved = current.get("link_feature_noise_snapshot")
            if saved is None or saved[0] is not self._last:
                raise RuntimeError("Missing command feature-noise result")
            snapshot = saved[2]
        mask = sample["pelvis_mask"].bool()
        keep = None if obs is None else obs.get("future_mask", None)
        if keep is None:
            keep = torch.ones_like(mask)
        check_field("future_mask", keep, mask.shape, mask.device, torch.bool)
        check_field(
            "platform ticks",
            sim._platform_ticks,
            (self._batch,),
            mask.device,
            torch.long,
        )
        check_field(
            "paired clip",
            sim._paired_assigned_clip,
            (self._batch,),
            mask.device,
            torch.long,
        )
        checks = {
            "pre-action reference frame": command._frame_indices == sample["frame"],
            "pre-action clip": command._clip_indices == sample["clip"],
            "platform clip": sim._paired_assigned_clip == sample["clip"],
            "platform ticks": sim._platform_ticks == 4 * (sample["frame"] - sample["start"]),
            "window start": command._start_frame_indices == sample["start"],
            "pre-action robot": command.robot.data.root_pos_w == sample["robot_root_w"],
            "pre-action robot orientation": command.robot.data.root_quat_w
            == sample["robot_quat_wxyz"],
            "current goal": command.get_ref_motion_root_global_pos_cur()
            == sample["reference_root_w"],
            "link mask": base.link_mask == self._last["actor"].link_mask,
            "random suffix": keep[:, :1]
            & (~((~keep[:, :-1]) & keep[:, 1:])).all(dim=1, keepdim=True),
        }
        if obs is not None:
            checks["1372 actor inputs"] = _compare_terms(obs, snapshot, self._layout, self._batch)
        require(checks)
        self._last_verified = self._snapshots
        if obs is not None:
            self._actions += 1
            self._stats[3:] += torch.stack(
                [mask.sum(), self._changed.sum(), (self._changed & keep).sum()]
            )
        return snapshot["actor"], keep

    def verify_action(self, obs_td) -> None:
        """Check each sampled actor input. Skip PPO update batches."""
        if obs_td is None:
            raise ValueError("Missing actor input")
        self._verify(obs_td)

    def pre_action(self, obs=None) -> dict:
        """Check a pre-action snapshot and export environment zero.

        Without the actual obs this is only a state check and will not count
        as a verified actor action.
        """
        actor, keep = self._verify(obs)
        return self._record(actor, keep)

    def summary(self) -> dict:
        """JSON summary. Snapshots include unused bootstrap states."""
        if not self._closed:
            self._check()
        rows, slots, changed, active, injected, visible = self._stats.tolist()
        return {
            "schema": "deckmotion_position_feedback_v1",
            "enabled": self._enabled,
            "actor_dim": 1372,
            "action_dim": 27,
            "feature_noise_wrapper": self._noise,
            "snapshots": self._snapshots,
            "rows": self._snapshots * self._batch,
            "active_rows": rows,
            "active_slots": slots,
            "changed_slots": changed,
            "verified_actions": self._actions,
            "verified_rows": self._actions * self._batch,
            "verified_active_slots": active,
            "verified_changed_slots": injected,
            "verified_visible_changed_slots": visible,
            "first": self._first,
            "last": self._final if self._closed or self._sample is None else self._record(),
        }

    def close(self):
        if self._closed:
            return
        base = self._base()
        intact = base is not None and vars(base).get("snapshot") is self._hook
        if intact:
            del base.snapshot
            _invalidate(base)
        self._closed = True
        if self._sample is not None:
            self._final = self._record()
        self._last = self._sample = self._changed = self._hook = None
        self._stats = self._stats.cpu()
        if not intact:
            raise RuntimeError("Native feedback hook was replaced before teardown")


def install(sim, *, enabled: bool = True) -> ObservationAudit:
    """Install before a fresh reset, after construction of algo.env._env."""
    return ObservationAudit(sim, enabled)
