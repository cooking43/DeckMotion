"""Single-clip closed-loop H1-2 evaluation. Isaac imports stay behind AppLauncher."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .actor import check_observations, load_weights, read_bundle
from .metrics import COMMANDS, DT, FUTURE, LEGS, score, synthetic_count


def select_mode(metadata, mode):
    upper = metadata["leg"] == "no_leg"
    default = "UpperBody-Mobile-7" if upper else "WholeBody-14"
    if mode is None:
        mode = default
    candidates = metadata["link_observation"]["mask"]["mode_candidates"]
    if mode not in candidates or (upper and mode != default):
        raise ValueError(f"Unsupported mode {mode!r} for {metadata['leg']}")
    if tuple(candidates[mode]) != COMMANDS.get(mode):
        raise ValueError("Command links differ between model and metric definitions")
    return mode


def evaluation_config(metadata, corpus, split, clip, output):
    """Disable training perturbations, keep one complete reference in one scene."""
    from holomotion.src.utils import config
    from omegaconf import OmegaConf

    from deckmotion.algorithms.checkpoints import actor_metadata
    from deckmotion.algorithms.config import build_config
    from deckmotion.datasets import Corpus

    source = Corpus(corpus, split=split).by_clip.get(clip)
    if source is None:
        raise ValueError(f"Clip {clip!r} is absent from split {split!r}")
    cfg = build_config(
        role=metadata["role"],
        leg=metadata["leg"],
        seed=metadata["seed"],
        corpus=corpus,
        output=output,
        iterations=1,
        split=split,
    )
    for name, field in actor_metadata(cfg).items():
        if field != metadata[name]:
            raise ValueError(f"Model and runtime differ in {name}")
    cfg.num_envs = 1
    cfg.env.config.replicate_physics = False
    cfg.env.config.simulation.episode_length_s = (source.length - 1) * DT + 10
    cfg.robot.motion.max_frame_length = 10000
    cfg.robot.motion.cache.swap_interval_steps = 1_000_000_000
    cfg.robot.motion.failure_replay.enabled = False
    native = Path(config.__file__).resolve().parents[2]
    cfg.domain_rand = OmegaConf.load(
        native / "config/env/domain_randomization/NO_domain_rand.yaml"
    ).domain_rand
    cfg.env.config.tracking_extensions.command_noise.enabled = False
    return config.compile_config(cfg, eval=True), source


def end_hold(sample):
    """Keep the endpoint addressable by appending five future-only samples."""
    data = sample.tensors
    n = sample.length
    valid = data["ref_platform_gimbal_valid"]
    if (
        n < FUTURE + 2
        or valid.shape != (n, 4)
        or valid.dtype != torch.bool
        or not valid[:-1].all()
        or not valid[-1, 0]
        or not torch.all(data["motion_fps"] == 50)
        or not torch.all(torch.diff(data["ref_platform_capture_mono_ns"]) == 20_000_000)
    ):
        raise ValueError("Missing 50 Hz frames or invalid 200 Hz deck targets")
    held = {
        "ref_dof_pos",
        "ref_rg_pos",
        "ref_rb_rot",
        "ref_root_pos",
        "ref_root_rot",
        "ref_platform_base_pos_xyz",
        "ref_platform_base_quat_xyzw",
        "ref_platform_deck_quat_xyzw",
        "motion_fps",
    }
    zero = {
        "ref_dof_vel",
        "ref_body_vel",
        "ref_body_ang_vel",
        "ref_root_vel",
        "ref_root_ang_vel",
        "ref_platform_gimbal_valid",
    }
    tails = {
        "ref_platform_capture_mono_ns": (
            data["ref_platform_capture_mono_ns"][-1] + torch.arange(1, FUTURE + 1) * 20_000_000
        ),
        "ref_platform_gimbal_200hz": data["ref_platform_gimbal_200hz"][-1, 0].expand(FUTURE, 4, 2),
        "frame_flag": data["frame_flag"].new_full((FUTURE,), 2),
    }
    if set(data) != held | zero | set(tails):
        raise ValueError("Unsupported paired sample fields")
    for name in held:
        tails[name] = data[name][-1:].expand(FUTURE, *data[name].shape[1:])
    for name in zero:
        tails[name] = data[name].new_zeros((FUTURE, *data[name].shape[1:]))
    padded = {key: torch.cat((value, tails[key])) for key, value in data.items()}
    return replace(sample, tensors=padded, length=n + FUTURE)


def _sample(dataset, source, split):
    indices = [i for i, w in enumerate(dataset.windows) if w.raw_motion_key == source.clip_key]
    if dataset.corpus.split != split or len(indices) != 1:
        raise ValueError("Expected one complete window from the requested split")
    sample = dataset[indices[0]]
    if (
        sample.raw_motion_key != source.clip_key
        or sample.length != source.length
        or dataset.windows[indices[0]].start != source.robot_start
        or sample.window_index != indices[0]
    ):
        raise ValueError("Dataset window and selected source interval differ")
    return sample


def preflight(*, model, corpus, split, clip, mode, output):
    """Resolve the simulation configuration and stage the selected clip on CPU."""
    from holomotion.src.training.h5_dataloader import ClipBatch

    from deckmotion.datasets.training import paired_training_builder

    metadata = read_bundle(model)
    mode = select_mode(metadata, mode)
    cfg, source = evaluation_config(metadata, corpus, split, clip, output)
    motion = cfg.robot.motion
    dataset, _, _ = paired_training_builder(corpus, split=split)(
        motion_cfg=motion,
        max_frame_length=motion.max_frame_length,
        min_window_length=motion.min_frame_length,
        world_frame_normalization=motion.world_frame_normalization,
        allowed_prefixes=motion.cache.allowed_prefixes,
    )
    try:
        sample = _sample(dataset, source, split)
        staged = ClipBatch.collate_fn([end_hold(sample)])
        return {
            "simulation_started": False,
            "split": split,
            "clip": clip,
            "source_frames": sample.length,
            "padded_frames": int(staged.lengths[0]),
            "mode": mode,
            "leg": metadata["leg"],
            "role": metadata["role"],
            "seed": metadata["seed"],
            "actor_sha256": metadata["sha256"],
        }
    finally:
        dataset.close()


def _initialize(algo, source, split, mode, leg):
    from holomotion.src.training.h5_dataloader import ClipBatch

    sim = algo.env._env
    command = sim.command_manager.get_term("ref_motion")
    cache = command._motion_cache
    # The upstream cache calls its active dataset "train" for both splits.
    dataset = cache._datasets["train"]
    sample = _sample(dataset, source, split)
    cache._current_batch = cache._stage_batch_blocking(ClipBatch.collate_fn([end_hold(sample)]))

    def fixed(num_envs, n_future_frames, device, *, deterministic_start=False):
        if num_envs != 1 or n_future_frames != FUTURE:
            raise ValueError("Expected one environment with a five-frame preview")
        ids = torch.zeros(1, dtype=torch.long, device=device)
        return ids, ids.clone()

    ids = torch.zeros(1, dtype=torch.long, device=sim.device)
    with patch.object(cache, "sample_env_assignments", fixed):
        sim._reset_idx(ids)
    command.force_realign_offline_eval_no_perturb(ids)
    # Native offline realignment overrides the no-leg training reset.
    if leg == "no_leg":
        robot = command.robot
        legs = [robot.joint_names.index(name) for name in LEGS]
        q = robot.data.default_joint_pos[ids][:, legs]
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=legs, env_ids=ids)
    sim.scene.write_data_to_sim()
    sim.sim.forward()
    sim.scene.update(sim.step_dt)
    command._link_observation_adapter.set_mode(mode, env_ids=ids)
    sim.observation_manager.reset(ids)
    obs = algo._wrap_obs_dict(sim.observation_manager.compute(update_history=True))
    algo._reset_rollout_forward_state()
    return sample, obs


@contextmanager
def _continuous_clip(sim):
    """Keep raw termination flags while suppressing physical and policy resets."""
    manager = sim.termination_manager
    reward = sim.reward_manager.compute
    terminate = manager.compute
    events = []

    def check(*args, **kwargs):
        combined = terminate(*args, **kwargs)
        flags = manager.terminated, manager.time_outs
        if combined.shape != (1,) or not torch.equal(combined, flags[0] | flags[1]):
            raise RuntimeError("Inconsistent single-environment termination")
        events.append((bool(flags[0][0]), bool(flags[1][0])))
        return torch.zeros_like(combined)

    def finish(*args, **kwargs):
        value = reward(*args, **kwargs)
        # Preserve the manager's own buffers. Only replace the aliases returned
        # to the policy so a fall cannot clear the transformer history.
        sim.reset_terminated = torch.zeros_like(manager.terminated)
        sim.reset_time_outs = torch.zeros_like(manager.time_outs)
        return value

    with (
        patch.object(manager, "compute", check),
        patch.object(sim.reward_manager, "compute", finish),
    ):
        yield events


def _copy(tensor):
    return tensor.detach().cpu().numpy().copy()


@torch.no_grad()
def rollout(algo, source, split, mode, metadata):
    """Record state t after the reference advances to t, including t = 0."""
    sim = algo.env._env
    command = sim.command_manager.get_term("ref_motion")
    cache = command._motion_cache
    platform = sim.scene["platform"]
    deck = platform.body_names.index("deck")
    actor = algo.accelerator.unwrap_model(algo.actor)
    sample, obs = _initialize(algo, source, split, mode, metadata["leg"])
    generation = cache.swap_index
    links = metadata["link_observation"]["link_names"]
    expected_mask = [link in COMMANDS[mode] for link in links]
    inputs, actions, states = [], [], []
    with _continuous_clip(sim) as events:
        for frame in range(sample.length):
            if (
                int(command._clip_indices[0]) != 0
                or int(command._frame_indices[0]) != frame
                or cache.swap_index != generation
                or command._swap_pending
                or int(cache.current_batch.window_indices[0]) != sample.window_index
                or int(sim._platform_ticks[0]) != 4 * frame
            ):
                raise RuntimeError(f"Reference or platform lost alignment at frame {frame}")
            states.append(
                {
                    "robot_body_world": _copy(command.robot_bodylink_global_pos_cur_urdf_order[0]),
                    "reference_body_world": _copy(
                        command.get_ref_motion_bodylink_global_pos_cur_urdf_order()[0]
                    ),
                    "robot_joint_pos": _copy(command.robot_dof_pos_cur_urdf_order[0]),
                    "reference_joint_pos": _copy(
                        command.get_ref_motion_dof_pos_cur_urdf_order()[0]
                    ),
                    "deck_xyz_xyzw": _copy(platform.data.body_link_pose_w[0, deck])[
                        [0, 1, 2, 4, 5, 6, 3]
                    ],
                }
            )
            if frame == sample.length - 1:
                break
            algo.env.feedback.verify_action(obs)
            inputs.append(_copy(actor.assembler(obs)[0]))
            obs = algo._rollout_forward(
                obs, actor_mode="inference", collect_transition=False, track_episode_stats=False
            )
            if bool(algo._last_rollout_dones[0]) or len(events) != frame + 1:
                raise RuntimeError("Unexpected policy reset or missing termination record")
            actions.append(_copy(algo._last_rollout_actions[0]))

    observations = np.stack(inputs)
    check_observations(observations)
    # The eight current terms precede the flattened future targets.
    mask = observations[:, 88:102]
    if not np.all(mask == np.asarray(expected_mask)) or not np.all(observations[:, 102:107] == 1):
        raise RuntimeError("Actor mask or five-frame preview validity changed during rollout")
    trace = {key: np.stack([row[key] for row in states]) for key in states[0]}
    flags = np.asarray(events)
    trace.update(
        split=split,
        clip=source.clip_key,
        session=source.session_id,
        mode=mode,
        leg=metadata["leg"],
        role=metadata["role"],
        seed=metadata["seed"],
        actor_sha256=metadata["sha256"],
        body_names=list(command.urdf_body_names),
        joint_names=list(command.urdf_dof_names),
        source_frames=sample.length,
        reference_frame=np.arange(sample.length),
        time_s=np.arange(sample.length) * DT,
        actions=np.stack(actions),
        terminated=flags[:, 0],
        truncated=flags[:, 1],
        synthetic_future_count=synthetic_count(sample.length),
    )
    return observations, trace


def run(*, model, corpus, split, clip, mode, output):
    from holomotion.src.algo.ppo_tf import PPOTF

    from deckmotion.environments.runtime import simulation

    metadata = read_bundle(model)
    mode = select_mode(metadata, mode)
    cfg, source = evaluation_config(metadata, corpus, split, clip, output)
    if cfg.num_processes != 1 or not torch.cuda.is_available():
        raise RuntimeError("Closed-loop evaluation needs one CUDA process")
    output.mkdir(parents=True, exist_ok=False)
    # Only the standard HoloMotion actor participates in test-time inference.
    with simulation() as session:
        algo = session.create(PPOTF, cfg, output, is_offline_eval=True)
        load_weights(algo.accelerator.unwrap_model(algo.actor), model)
        observations, trace = rollout(algo, source, split, mode, metadata)
        del algo
        # Preserve the observations if SDK teardown fails. Only the caller
        # writes metrics.json, after simulation() has returned.
        report = score(trace)
        np.save(output / "observations.npy", observations, allow_pickle=False)
        np.savez_compressed(output / "trajectory.npz", **trace)
    return report
