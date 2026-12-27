"""Run the frozen student on a single sequence of pre-normalization inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np

OBS_DIM = 1372
ACTION_DIM = 27


def read_bundle(directory):
    """Verify the model identity before constructing either runtime."""
    root = Path(directory)
    meta = json.loads((root / "actor.json").read_text(encoding="utf-8"))
    if (
        meta.get("role") != "student"
        or meta.get("leg") not in ("full_leg", "no_leg")
        or type(meta.get("seed")) is not int
    ):
        raise ValueError("Expected a student bundle with a leg condition and seed")
    with (root / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != meta["sha256"]:
        raise ValueError("Actor weights do not match actor.json")
    return meta


def load_weights(actor, directory):
    """Restore all actor parameters and running statistics without a pickled checkpoint."""
    from safetensors.torch import load_file

    state = load_file(str(Path(directory) / "model.safetensors"), device="cpu")
    actor.load_state_dict(state, strict=True)
    actor.eval()
    if not actor.obs_norm_enabled or actor.flat_obs_dim != OBS_DIM:
        raise ValueError("Expected the normalized 1,372-dimensional actor")


def check_observations(observations):
    if (
        not isinstance(observations, np.ndarray)
        or observations.ndim != 2
        or not len(observations)
        or observations.shape[1] != OBS_DIM
        or observations.dtype != np.float32
        or not np.isfinite(observations).all()
    ):
        raise ValueError(f"Expected a finite float32 [steps, {OBS_DIM}] array")


def infer(directory, observations):
    """Return deterministic raw actor actions. Each call starts a fresh KV cache."""
    check_observations(observations)
    meta = read_bundle(directory)

    import torch
    from holomotion.src.evaluation.checkpoint_onnx_parity import (
        actor_example_from_flat,
        construct_checkpoint_actor,
    )
    from omegaconf import OmegaConf

    # Only saved policy fields are needed. The critic and environment are absent.
    config = OmegaConf.create(
        {
            "algo": {
                "config": {
                    **meta["policy"],
                    "module_dict": {"actor": meta["actor"]},
                }
            },
            "link_observation": meta["link_observation"],
        }
    )
    example = actor_example_from_flat(observations[:1], config)
    actor = construct_checkpoint_actor(config, example)
    load_weights(actor, directory)
    result = np.empty((len(observations), ACTION_DIM), dtype=np.float32)
    with torch.no_grad():
        actor.reset_kv_cache(1, "cpu")
        for i, row in enumerate(observations):
            obs = actor_example_from_flat(row[None], config)
            output = actor(obs, mode="inference", update_obs_norm=False)
            result[i] = output.get("actions")[0].numpy()
    if not np.isfinite(result).all():
        raise ValueError("The actor produced a nonfinite action")
    return result
