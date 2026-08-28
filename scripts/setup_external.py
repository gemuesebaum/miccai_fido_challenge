#!/usr/bin/env python3
"""List or clone external research repositories into this standalone project."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


REPOSITORIES = {
    "fido": "https://github.com/SynthesEyes-GmbH/fido.git",
    "xoct": "https://github.com/uci-cbcl/XOCT.git",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=sorted(REPOSITORIES))
    parser.add_argument("--list", action="store_true", help="List configured repositories without cloning")
    args = parser.parse_args()
    if args.list or not args.names:
        for name, url in REPOSITORIES.items():
            print(f"{name:8} {url}")
        return

    root = Path(__file__).resolve().parents[1] / "external"
    root.mkdir(exist_ok=True)
    for name in args.names:
        destination = root / name
        if destination.exists():
            print(f"Skipping existing destination: {destination}")
            continue
        subprocess.run(["git", "clone", "--filter=blob:none", REPOSITORIES[name], str(destination)], check=True)


if __name__ == "__main__":
    main()

