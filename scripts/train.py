"""Fine-tune HoloMotion on the paired simulator, one stage per process."""

import argparse
import inspect
import json
from pathlib import Path

from deckmotion.algorithms.config import LEGS, ROLES, build_config


def preflight(cfg):
    from holomotion.src.algo.ppo_tf import PPOTF
    from safetensors import safe_open

    from deckmotion.algorithms.checkpoints import check_teacher, digest
    from deckmotion.datasets.training import paired_training_builder

    if "_deckmotion_hooks" not in inspect.getsource(PPOTF.update):
        raise RuntimeError(
            "Run scripts/bootstrap_holomotion.py and check PYTHONPATH for the PPO patch"
        )
    algo = cfg.algo.config
    corpus = cfg.env.config.paired.corpus_manifest
    motion = cfg.robot.motion
    dataset, _, _ = paired_training_builder(corpus)(
        motion_cfg=motion,
        max_frame_length=motion.max_frame_length,
        min_window_length=motion.min_frame_length,
        world_frame_normalization=motion.world_frame_normalization,
        allowed_prefixes=motion.cache.allowed_prefixes,
    )
    try:
        windows = len(dataset)
        if windows != 229 or len(dataset.corpus.manifests) != 65:
            raise ValueError("Expected the DeckMotion v1 training split")
    finally:
        dataset.close()

    report = dict(
        **dict(algo.deckmotion),
        learner=cfg.algo._target_,
        output=cfg.experiment_dir,
        iterations=algo.num_learning_iterations,
        environments=cfg.num_envs,
        rollout_steps=algo.num_steps_per_env,
        corpus_sha256=digest(corpus),
        training_windows=windows,
        position_feedback=cfg.env.config.position_feedback,
        checkpoint=cfg.checkpoint,
        checkpoint_sha256=None,
    )
    if cfg.checkpoint is not None:
        path = Path(cfg.checkpoint)
        if path.suffix != ".pt":
            raise ValueError("Expected a native HoloMotion .pt checkpoint")
        report["checkpoint_sha256"] = digest(path)
        for name in ("actor", "critic"):
            weights = path.with_suffix("") / name / "model.safetensors"
            with safe_open(str(weights), framework="pt", device="cpu") as model:
                if not model.keys():
                    raise ValueError(f"Empty {name} checkpoint")
            report[f"initial_{name}_sha256"] = digest(weights)
    if algo.deckmotion.role == "student":
        _, report["teacher"] = check_teacher(cfg)
        report["beta"] = algo.teacher_distillation.beta
    return report


def initial_rewards(manager):
    """Capture active manager weights after initialization, before the first rollout."""
    from deckmotion.algorithms.checkpoints import digest

    terms = {}
    for name in manager.active_terms:
        term = manager.get_term_cfg(name)
        implementation = term.func if inspect.isroutine(term.func) else type(term.func)
        source = inspect.getsourcefile(implementation)
        terms[name] = {
            "weight": float(term.weight),
            "params": term.params,
            "implementation": f"{implementation.__module__}.{implementation.__qualname__}",
            "source_sha256": digest(source) if source else None,
        }
    return terms


def train(cfg, report):
    import torch
    from hydra.utils import get_class
    from omegaconf import OmegaConf

    from deckmotion.environments.runtime import simulation

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires Isaac Lab and CUDA. Use --dry-run for CPU checks")
    output = Path(cfg.experiment_dir)
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    cls = get_class(cfg.algo._target_)

    def record(status):
        report["status"] = status
        tmp = output / "status.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(output / "status.json")

    record("starting")
    try:
        with simulation() as session:
            algo = session.create(cls, cfg, output)
            algo.load(cfg.checkpoint)
            if (
                algo.current_learning_iteration != 0
                or algo.num_actions != 27
                or algo.seed != report["seed"]
            ):
                raise RuntimeError("Unexpected starting iteration, action count or seed")
            if algo.env._env.platform_physics_steps != 0:
                raise RuntimeError("Unexpected platform activity before training")
            rewards = initial_rewards(algo.env._env.reward_manager)
            (output / "initial_rewards.json").write_text(
                json.dumps(rewards, indent=2, default=repr, allow_nan=False) + "\n"
            )
            del rewards
            record("training")
            algo.learn()
            steps = int(algo.env._env.platform_physics_steps)
            expected = 4 * report["rollout_steps"] * report["iterations"]
            if steps != expected or not algo._final_saved:
                raise RuntimeError("Incomplete training budget or missing final checkpoint")
            report.update(
                physics_steps=steps, final_checkpoint=f"model_{algo.current_learning_iteration}.pt"
            )
            if algo.env.feedback:
                report["valid_load_rows"] = algo.valid_load_rows
                report["feedback"] = algo.env.feedback.summary()
                if report["feedback"]["verified_actions"] * 4 != steps:
                    raise RuntimeError("Feedback was not verified for each rollout action")
            record("updates_complete")
            del algo
        record("closed")
    except BaseException as exc:
        report["error"] = str(exc)
        record("failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--leg", choices=LEGS, default="full_leg")
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--iterations", type=int, default=512)
    parser.add_argument("--corpus", type=Path, default=Path("dataset/deckmotion-v1/corpus.json"))
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--checkpoint", type=Path, help="Initial HoloMotion .pt and sibling model directory"
    )
    parser.add_argument(
        "--teacher", type=Path, help="Teacher actor.json or a DeckMotion teacher .pt"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and supplied files without Isaac",
    )
    args = parser.parse_args()
    if not args.dry_run and args.checkpoint is None:
        parser.error("Training requires --checkpoint")
    if (args.role == "student") != bool(args.teacher):
        parser.error("Supply --teacher exactly when --role student")
    if args.output.exists():
        parser.error("Choose a new --output path")
    cfg = build_config(**{k: v for k, v in vars(args).items() if k != "dry_run"})
    report = preflight(cfg)
    print(json.dumps(report, indent=2), flush=True)
    if not args.dry_run:
        train(cfg, report)


if __name__ == "__main__":
    main()
