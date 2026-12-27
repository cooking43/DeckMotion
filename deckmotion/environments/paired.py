"""H1-2 tracking on a two-axis moving deck. Import only after AppLauncher starts."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import holomotion.src.env.isaaclab_components.isaaclab_motion_tracking_command as native_command
import holomotion.src.env.motion_tracking as native_motion
import isaaclab.envs.manager_based_env as isaac_base
import isaaclab.sim as sim_utils
import torch
from holomotion.src.env.mode_masked_motion_tracking import ModeMaskedMotionTrackingEnv
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import TerminationTermCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensorCfg
from pxr import Gf, UsdGeom

from deckmotion.datasets.training import scoped_paired_builder

from .cache import gather_platform_reset, gather_platform_substep, paired_window_end
from .feedback import install

ROOT = Path(__file__).resolve().parents[2]


class LoweredGroundScene(InteractiveScene):
    """Keep the terrain contract while moving its collider below the deck."""

    def __init__(self, cfg):
        super().__init__(cfg)
        if self.terrain is None:
            raise ValueError("The native scene must retain its terrain asset")
        prim = self.stage.GetPrimAtPath(self.terrain.cfg.prim_path)
        if prim.IsValid() and not prim.GetTypeName():
            # Isaac's plane importer creates an untyped parent above its
            # geometry. Give that existing parent a transformable schema.
            prim = UsdGeom.Xform.Define(self.stage, self.terrain.cfg.prim_path).GetPrim()
        xform = UsdGeom.Xformable(prim)
        if not prim.IsValid() or not xform:
            children = (
                [(str(p.GetPath()), p.GetTypeName()) for p in prim.GetChildren()]
                if prim.IsValid()
                else []
            )
            raise ValueError(
                f"Terrain root cannot be moved below the platform: path={self.terrain.cfg.prim_path}, type={prim.GetTypeName() if prim.IsValid() else 'missing'}, children={children}"
            )
        xform.AddTranslateOp(opSuffix="platform_guard_floor").Set(Gf.Vec3d(0, 0, -2))


def add_platform(native_builder, scene_config_dict, *args, **kwargs):
    cfg = native_builder(scene_config_dict, *args, **kwargs)
    if cfg.replicate_physics:
        raise ValueError("The paired deck requires nonreplicated physics for contact filtering")
    if float(cfg.env_spacing) < 5.0:
        raise ValueError("A 4 m platform requires at least 5 m environment spacing")
    # A grid plane gives the same per-environment origins as the cloned scene.
    cfg.terrain = cfg.terrain.replace(
        terrain_type="plane", terrain_generator=None, max_init_terrain_level=None
    )
    cfg.platform = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Platform",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(ROOT / "assets/gimbal.urdf"),
            fix_base=True,
            merge_fixed_joints=False,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0), joint_pos={".*": 0.0}),
        actuators={
            "gimbal": ImplicitActuatorCfg(
                joint_names_expr=["roll", "pitch"],
                stiffness=2_000_000.0,
                damping=60_000.0,
                effort_limit_sim=5_000.0,
                velocity_limit_sim=10.0,
            )
        },
    )
    # Isaac Lab only supports one sensor body per filtered contact view.
    # Keep these training-only signals out of the actor observation schema.
    for side in ("left", "right"):
        setattr(
            cfg,
            f"deck_contact_{side}",
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{side}_ankle_roll_link",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Platform/deck"],
                update_period=0.0,
            ),
        )
    return cfg


def install_nominal_leg_reset(command):
    original = command._align_dof_to_ref
    legs = [
        i
        for i, name in enumerate(command.robot.joint_names)
        if any(part in name for part in ("hip_", "knee_", "ankle_"))
    ]
    if len(legs) != 12:
        raise ValueError("Expected exactly twelve named H1-2 leg joints")

    def align(env_ids):
        original(env_ids)
        ids = torch.as_tensor(env_ids, device=command.device, dtype=torch.long).view(-1)
        if ids.numel() == 0:
            return
        robot = command.robot
        positions = robot.data.default_joint_pos[ids][:, legs]
        robot.write_joint_state_to_sim(
            positions, torch.zeros_like(positions), joint_ids=legs, env_ids=ids
        )

    command._align_dof_to_ref = align


class PairedPlatformManager(ManagerBasedRLEnv):
    """Drive the platform with the same cache index and frame as the robot."""

    def __init__(self, *args, **kwargs):
        self._platform_ticks = None
        self.platform_physics_steps = 0
        self.paired_start_tick = 0
        self._paired_assigned_clip = None
        self._paired_cache_generation = None
        super().__init__(*args, **kwargs)
        if abs(self.physics_dt - 0.005) > 1e-9 or self.cfg.decimation != 4:
            raise ValueError("Platform task requires 200 Hz physics and 50 Hz control")
        platform = self.scene["platform"]
        if platform.is_fixed_base is not True or set(platform.joint_names) != {"roll", "pitch"}:
            raise ValueError("Expected a fixed-base roll/pitch platform")
        self._platform_indices = [
            platform.joint_names.index("roll"),
            platform.joint_names.index("pitch"),
        ]
        self._platform_ticks = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        # Compare true platform base location with the native reference origin;
        # a terrain/cloner layout mismatch would invalidate reset alignment.
        base_xy = platform.data.root_link_pos_w[:, :2]
        if not torch.allclose(base_xy, self.scene.env_origins[:, :2], atol=1e-4, rtol=0):
            raise ValueError("Platform centers differ from reference environment origins")

        self._paired_assigned_clip = torch.full_like(self._platform_ticks, -1)

    def _reset_idx(self, env_ids):
        # Native reset first chooses the new human reference assignments.
        ManagerBasedRLEnv._reset_idx(self, env_ids)
        if self._platform_ticks is None or len(env_ids) == 0:
            return
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).view(-1)
        self._align_paired_platform(ids)

    def _align_paired_platform(self, ids, *, new_cache_generation=False):
        command = self.command_manager.get_term("ref_motion")
        cache = command._motion_cache
        angles, rates, base_pos, base_q = gather_platform_reset(
            cache,
            command._clip_indices[ids],
            command._frame_indices[ids],
            physics_dt=self.physics_dt,
        )
        platform = self.scene["platform"]
        angles, rates = angles.to(self.device), rates.to(self.device)
        pose = torch.cat(
            (
                self.scene.env_origins[ids] + base_pos.to(self.device),
                base_q.to(self.device)[:, [3, 0, 1, 2]],
            ),
            dim=-1,
        )
        ordered_q = torch.zeros((len(ids), 2), device=self.device)
        ordered_qd = torch.zeros_like(ordered_q)
        ordered_q[:, self._platform_indices] = angles
        ordered_qd[:, self._platform_indices] = rates
        platform.write_root_pose_to_sim(pose, env_ids=ids)
        platform.write_joint_state_to_sim(ordered_q, ordered_qd, env_ids=ids)
        platform.set_joint_position_target(ordered_q, env_ids=ids)
        platform.reset(env_ids=ids)
        self._platform_ticks[ids] = 0
        self._paired_assigned_clip[ids] = command._clip_indices[ids]
        generation = int(cache.swap_index)
        if self._paired_cache_generation is None or new_cache_generation:
            self._paired_cache_generation = generation
        elif generation != self._paired_cache_generation:
            raise RuntimeError("Paired cache changed without the paired barrier handler")

    def step(self, action):
        command = self.command_manager.get_term("ref_motion")
        cache = command._motion_cache
        if (
            self._paired_cache_generation != int(cache.swap_index)
            or self._paired_assigned_clip is None
            or not torch.equal(self._paired_assigned_clip, command._clip_indices)
        ):
            raise RuntimeError("Native clip assignment changed without a paired platform reset")
        platform = self.scene["platform"]
        original_step = self.sim.step
        phase = 0

        def step_with_paired_deck(*args, **kwargs):
            nonlocal phase
            if phase >= 4:
                raise RuntimeError("Unexpected number of platform physics substeps")
            target, _, _ = gather_platform_substep(
                cache, command._clip_indices, command._frame_indices, phase
            )
            ordered = torch.zeros((self.num_envs, 2), device=self.device)
            ordered[:, self._platform_indices] = target.to(self.device)
            platform.set_joint_position_target(ordered)
            platform.write_data_to_sim()
            result = original_step(*args, **kwargs)
            self._platform_ticks += 1
            self.platform_physics_steps += 1
            phase += 1
            return result

        self.sim.step = step_with_paired_deck
        try:
            result = ManagerBasedRLEnv.step(self, action)
            if phase != 4:
                raise RuntimeError("Expected exactly four platform physics substeps")
            return result
        finally:
            self.sim.step = original_step


class PairedMotionTrackingEnv(ModeMaskedMotionTrackingEnv):
    """Build one paired scene in an isolated process, restoring all builders."""

    def _init_isaaclab_env(self):
        cfg = self.config.paired
        original_termination = native_motion.build_terminations_config

        def add_paired_termination(*args, **kwargs):
            terminations = original_termination(*args, **kwargs)
            terminations.paired_window_end = TerminationTermCfg(
                func=paired_window_end, time_out=True
            )
            return terminations

        with (
            scoped_paired_builder(native_command, str(cfg.corpus_manifest), split=cfg.split),
            patch.object(
                native_motion,
                "build_scene_config",
                partial(add_platform, native_motion.build_scene_config),
            ),
            patch.object(native_motion, "ManagerBasedRLEnv", PairedPlatformManager),
            patch.object(native_motion, "build_terminations_config", add_paired_termination),
            patch.object(isaac_base, "InteractiveScene", LoweredGroundScene),
        ):
            result = super()._init_isaaclab_env()

        command = self._env.command_manager.get_term("ref_motion")
        if "paired_window_end" not in self._env.termination_manager.active_terms:
            raise ValueError("Paired-window termination was not installed")
        leg_initialization = str(cfg.get("leg_initialization", "reference"))
        if leg_initialization == "nominal":
            install_nominal_leg_reset(command)
        elif leg_initialization != "reference":
            raise ValueError("Leg initialization must be reference or nominal")
        native_swap = command.apply_cache_swap_if_pending_barrier

        def paired_barrier_swap(*args, **kwargs):
            changed = native_swap(*args, **kwargs)
            if changed:
                ids = command._filter_env_ids_for_motion_task(
                    torch.arange(self._env.num_envs, device=self._env.device)
                )
                if len(ids) != self._env.num_envs:
                    raise ValueError(
                        "Paired tracking supports motion tracking in every environment"
                    )
                self._env._align_paired_platform(ids, new_cache_generation=True)
                # The first post-reset contact snapshot must remain masked
                # until a physics step has actually refreshed each sensor.
                for side in ("left", "right"):
                    self._env.scene.sensors[f"deck_contact_{side}"].reset(env_ids=ids)
            return changed

        command.apply_cache_swap_if_pending_barrier = paired_barrier_swap
        self.feedback = install(self._env)
        return result
