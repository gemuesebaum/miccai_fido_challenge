#!/usr/bin/env python3
"""Inspect downloaded FIDO data and write a manifest; never downloads restricted data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


VOLUME_SUFFIXES = {".npy", ".npz"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def describe(path: Path) -> dict[str, object]:
    record: dict[str, object] = {"path": str(path.resolve()), "bytes": path.stat().st_size}
    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            record.update(kind="volume", shape=list(array.shape), dtype=str(array.dtype))
        elif path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                record.update(
                    kind="archive",
                    arrays={key: {"shape": list(archive[key].shape), "dtype": str(archive[key].dtype)} for key in archive.files},
                )
        elif path.suffix.lower() in IMAGE_SUFFIXES:
            with Image.open(path) as image:
                record.update(kind="image", shape=[image.height, image.width], mode=image.mode)
    except Exception as error:  # Manifest should expose malformed files, not hide them.
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded FIDO directory (kept in place)")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error(f"source is not a directory: {args.source}")

    candidates = sorted(
        path for path in args.source.rglob("*")
        if path.is_file() and path.suffix.lower() in VOLUME_SUFFIXES | IMAGE_SUFFIXES
    )
    manifest = {
        "source": str(args.source.resolve()),
        "file_count": len(candidates),
        "files": [describe(path) for path in candidates],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Inspected {len(candidates)} candidate files")
    print(f"Manifest: {args.manifest.resolve()}")


if __name__ == "__main__":
    main()

