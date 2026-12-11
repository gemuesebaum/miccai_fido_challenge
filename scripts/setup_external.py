#!/usr/bin/env python3
"""Clone the external repositories into external/, each at the commit pinned in external-lock.json.

    python scripts/setup_external.py            # all repositories
    python scripts/setup_external.py romav2     # only one
    python scripts/setup_external.py --list

fido    the official challenge code: data explorer, local ingestion and scoring
romav2  the RoMa v2 dense matcher used by the registration pipeline
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "external-lock.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"repositories to clone, from {sorted(LOCK)} (default: all)")
    parser.add_argument("--list", action="store_true", help="list the pinned repositories without cloning")
    args = parser.parse_args()
    unknown = set(args.names) - set(LOCK)
    if unknown:
        parser.error(f"unknown repositories: {sorted(unknown)}; choose from {sorted(LOCK)}")
    if args.list:
        for name, entry in LOCK.items():
            print(f"{name:8} {entry['repository']} @ {entry['commit'][:12]}")
        return

    (ROOT / "external").mkdir(exist_ok=True)
    for name in args.names or sorted(LOCK):
        destination = ROOT / "external" / name
        if destination.exists():
            print(f"Skipping existing destination: {destination}")
            continue
        entry = LOCK[name]
        subprocess.run(["git", "clone", "--filter=blob:none", entry["repository"], str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--quiet", entry["commit"]], check=True)
        print(f"{name}: {entry['commit'][:12]}")


if __name__ == "__main__":
    main()
