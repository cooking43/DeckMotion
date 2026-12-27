"""Install the paired data, optionally including the native-rate measurements."""

import argparse
from pathlib import Path

from deckmotion.artifacts import ROOT, install
from deckmotion.datasets.check import check_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Directory with offline ZIP files")
    parser.add_argument("--raw", action="store_true", help="Also install native-rate data")
    args = parser.parse_args()
    for key in ["paired", "raw"] if args.raw else ["paired"]:
        path = ROOT / "dataset" / ("deckmotion-raw-v1" if key == "raw" else "deckmotion-v1")
        if path.exists():
            check_files(path)
            print(f"Existing files verified in {path.relative_to(ROOT)}")
        else:
            install(key, args.from_dir)


if __name__ == "__main__":
    main()
