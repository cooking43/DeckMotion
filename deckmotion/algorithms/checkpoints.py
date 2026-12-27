"""Portable model bundles. The native optimizers are always initialized fresh."""

import hashlib
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from .distillation import PrivilegedTeacherResidual


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def actor_metadata(cfg):
    algo = cfg.algo.config
    policy = OmegaConf.to_container(algo, resolve=True)
    return {
        **dict(algo.deckmotion),
        "actor": policy["module_dict"]["actor"],
        "link_observation": OmegaConf.to_container(cfg.link_observation, resolve=True),
        "policy": {
            key: policy[key]
            for key in (
                "init_noise_std",
                "noise_std_type",
                "fix_sigma",
                "min_sigma",
                "max_sigma",
                "aux_state_pred",
            )
        },
    }


def check_teacher(cfg):
    """Check the paired seed, actor interpretation and both sets of weights."""
    source = cfg.algo.config.teacher_distillation.teacher
    if not source:
        raise ValueError("The student requires --teacher")
    path = Path(source).resolve(strict=True)
    if path.suffix == ".pt":
        path = path.with_suffix("") / "actor/actor.json"
    record = json.loads(path.read_text())
    for key, value in dict(actor_metadata(cfg), role="teacher").items():
        if record.get(key) != value:
            raise ValueError(f"Teacher {key} does not match this student")
    files = {
        "sha256": path.parent / "model.safetensors",
        "residual_sha256": path.parent / "residual.safetensors",
    }
    for key, file in files.items():
        if record[key] != digest(file):
            raise ValueError(f"Teacher weights do not match {path.name}: {file.name}")
    return path.parent, {key: record[key] for key in files}


def frozen_teacher(cfg, device):
    """Build a separate actor without consuming the student's RNG stream."""
    from holomotion.src.evaluation.checkpoint_onnx_parity import (
        actor_example_from_flat,
        construct_checkpoint_actor,
    )

    root, identity = check_teacher(cfg)
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        example = actor_example_from_flat(torch.zeros(1, 1372), cfg)
        actor = construct_checkpoint_actor(cfg, example)
        actor.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        residual = PrivilegedTeacherResidual()
        residual.load_state_dict(load_file(root / "residual.safetensors"), strict=True)
    for module in (actor, residual):
        module.to(device).eval().requires_grad_(False)
    return actor, residual, identity


class FinalCheckpoint:
    """Save only the last model. Native PPO also calls save at iteration zero."""

    def save(self, path, infos=None):
        iteration = int(self.current_learning_iteration)
        if iteration + 1 != self.num_learning_iterations or getattr(self, "_final_saved", False):
            return
        checkpoint = Path(path)
        root = checkpoint.with_suffix("")
        root.mkdir()
        for kind in ("actor", "critic"):
            self.accelerator.save_model(getattr(self, kind), str(root / kind))
        folder = root / "actor"
        metadata = actor_metadata(self.config._get_root())
        metadata["sha256"] = digest(folder / "model.safetensors")
        state = {"iter": iteration, "infos": infos, "deckmotion": dict(self.config.deckmotion)}
        if metadata["role"] == "teacher":
            residual = {
                k: v.detach().cpu() for k, v in self._deckmotion_hooks.residual.state_dict().items()
            }
            save_file(residual, folder / "residual.safetensors")
            metadata["residual_sha256"] = digest(folder / "residual.safetensors")
            state["privileged_teacher"] = {"residual": residual, "action_dim": self.num_actions}
        elif metadata["role"] == "student":
            hooks = self._deckmotion_hooks
            state["teacher_distillation"] = {"teacher_identity": hooks.identity, "beta": hooks.beta}
        (folder / "actor.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with checkpoint.open("xb") as stream:
            torch.save(state, stream)
        self._final_saved = True
