"""Compose the same H1-2 actor, task and PPO settings for train and test."""

from importlib.util import find_spec
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
ROLES = ("teacher", "student")
LEGS = ("full_leg", "no_leg")


def _robot_assets(cfg):
    package = find_spec("holoretarget")
    if package is None or not package.origin:
        raise ImportError("Install the patched HoloMotion dependencies first")
    upstream = Path(package.origin).resolve().parents[1]
    asset = cfg.robot.asset
    asset.urdf_file = str((upstream / asset.urdf_file).resolve(strict=True))
    asset.assetFileName = str(upstream / asset.assetFileName)
    cfg.robot.motion.asset.assetFileName = asset.assetFileName


def build_config(
    *, role, leg, seed, corpus, output, checkpoint=None, teacher=None, iterations=512, split="train"
):
    """Build a fresh scene configuration. Only the train CLI can launch updates."""
    from holomotion.src.motion_tracking.link_actor_packing import link_actor_layout
    from holomotion.src.utils.config import setup_hydra_resolvers

    from deckmotion.datasets import Corpus

    if role not in ROLES or leg not in LEGS or split not in ("train", "test"):
        raise ValueError("Invalid role, leg condition or split")
    if iterations < 1 or not 0 <= seed < 2**32:
        raise ValueError("Iterations must be positive and seed must be a uint32")
    if teacher is not None and role != "student":
        raise ValueError("Only the student uses a teacher checkpoint")
    setup_hydra_resolvers()
    parts = ["training/ppo.yaml", "robot/h1_2.yaml", "environment/scene.yaml"]
    if leg == "no_leg":
        parts.append("environment/no_leg.yaml")
    cfg = OmegaConf.merge(*(OmegaConf.load(CONFIGS / name) for name in parts))
    cfg.experiment_name = f"deckmotion_{leg}_{role}_{seed}"
    cfg.experiment_dir = str(Path(output).resolve())
    cfg.checkpoint = str(Path(checkpoint).resolve()) if checkpoint else None
    corpus = Path(corpus).resolve(strict=True)
    entries = Corpus(corpus, split=split)
    cfg.train_hdf5_roots = [str(Path(p).parent) for p in entries.manifests]
    _robot_assets(cfg)
    env = cfg.env.config
    env.seed = seed
    env.paired.corpus_manifest = str(corpus)
    env.paired.split = split
    env.position_feedback = True
    prefix = "NoLeg" if leg == "no_leg" else ""
    cfg.algo._target_ = f"deckmotion.algorithms.ppo.{prefix}{role.title()}PPO"
    algo = cfg.algo.config
    algo.num_learning_iterations = algo.save_interval = iterations
    algo.deckmotion = {"role": role, "leg": leg, "seed": seed}
    special = OmegaConf.load(CONFIGS / "training/distillation.yaml")
    if role == "teacher":
        algo.privileged_teacher = special.teacher
    if role == "student":
        algo.teacher_distillation = special.student
        algo.teacher_distillation.teacher = str(Path(teacher).resolve()) if teacher else None

    layout = link_actor_layout(cfg.link_observation, algo.module_dict.actor.obs_schema)
    if (layout["actor_dim"], layout["dof_count"], env.commands.ref_motion.params.n_fut_frames) != (
        1372,
        27,
        5,
    ):
        raise ValueError("Unexpected H1-2 actor, action or preview dimensions")
    return cfg
