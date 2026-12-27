"""Install exactly one teacher or student from the reference seed."""

import argparse
from pathlib import Path

from deckmotion.artifacts import install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Directory with offline ZIP files")
    parser.add_argument("--role", choices=("student", "teacher"), default="student")
    parser.add_argument("--leg", choices=("full_leg", "no_leg"), default="full_leg")
    args = parser.parse_args()
    install(f"{args.leg}/{args.role}", args.from_dir)


if __name__ == "__main__":
    main()
