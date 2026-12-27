"""Run one closed-loop simulation, replay actor inputs, or score a recording."""

import argparse
import json
from pathlib import Path

import numpy as np

from deckmotion.evaluation.actor import OBS_DIM, infer
from deckmotion.evaluation.metrics import load_trajectory, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("infer", help="Replay one clip on CPU")
    replay.add_argument("--model", required=True, type=Path)
    inputs = replay.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--observations", type=Path, help="float32 [T, 1372] NPY")
    inputs.add_argument("--smoke-test", action="store_true", help="Use two synthetic zero rows")
    replay.add_argument("--output", type=Path, required=True, help="Actions NPY")
    simulate = commands.add_parser("simulate", help="Run Isaac Lab on a complete clip")
    simulate.add_argument("--model", required=True, type=Path)
    simulate.add_argument("--corpus", type=Path, default=Path("dataset/deckmotion-v1/corpus.json"))
    simulate.add_argument("--split", choices=["train", "test"], default="test")
    simulate.add_argument("--clip", required=True)
    simulate.add_argument("--mode", help="Defaults to WholeBody-14 or UpperBody-Mobile-7")
    simulate.add_argument("--output", type=Path, required=True, help="New directory")
    simulate.add_argument(
        "--dry-run",
        action="store_true",
        help="Check weights, mode and sample on CPU without starting Isaac Lab",
    )
    scoring = commands.add_parser("score", help="Rescore a complete trajectory")
    scoring.add_argument("--trajectory", type=Path, required=True)
    scoring.add_argument("--output", type=Path, help="Optional JSON report")
    summary = commands.add_parser(
        "aggregate", help="Average a complete test split for one model and mode"
    )
    summary.add_argument("--corpus", type=Path, default=Path("dataset/deckmotion-v1/corpus.json"))
    summary.add_argument("--trajectories", type=Path, nargs="+", required=True)
    summary.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()

    if args.output is not None and not getattr(args, "dry_run", False):
        if args.output.exists():
            parser.error(f"Use a new output path. Already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "infer":
        obs = (
            np.zeros((2, OBS_DIM), dtype=np.float32)
            if args.smoke_test
            else np.load(args.observations, allow_pickle=False)
        )
        actions = infer(args.model, obs)
        with args.output.open("xb") as stream:
            np.save(stream, actions, allow_pickle=False)
        print(f"Saved {len(actions)} actions to {args.output}")
        return
    if args.command == "simulate":
        from deckmotion.evaluation.simulator import preflight, run

        runner = preflight if args.dry_run else run
        result = runner(
            model=args.model,
            corpus=args.corpus,
            split=args.split,
            clip=args.clip,
            mode=args.mode,
            output=args.output,
        )
        output = None if args.dry_run else args.output / "metrics.json"
    elif args.command == "aggregate":
        from deckmotion.evaluation.aggregate import aggregate_files

        result = aggregate_files(args.trajectories, args.corpus)
        output = args.output
    else:
        result = score(load_trajectory(args.trajectory))
        output = args.output
    report = json.dumps(result, indent=2, allow_nan=False)
    if output is not None:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
