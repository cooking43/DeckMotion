"""Save a static PNG of paired reference data or one recorded evaluation."""

import argparse
from pathlib import Path

from deckmotion.evaluation.metrics import load_trajectory
from deckmotion.visualization.plots import reference_plot, trajectory_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trajectory", type=Path, help="A trajectory.npz from evaluate.py")
    source.add_argument("--clip", help="A DeckMotion reference clip ID")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--corpus", type=Path, default=Path("dataset/deckmotion-v1/corpus.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Use a new .png output path")
    if args.trajectory:
        figure = trajectory_plot(load_trajectory(args.trajectory))
    else:
        from deckmotion.datasets import Corpus

        source_clip = Corpus(args.corpus, split=args.split).by_clip.get(args.clip)
        if source_clip is None:
            parser.error(f"Clip {args.clip!r} is absent from split {args.split!r}")
        figure = reference_plot(source_clip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        figure.savefig(stream, dpi=160, format="png")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
