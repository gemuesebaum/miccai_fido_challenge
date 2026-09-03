#!/usr/bin/env python3
"""Stream OCT slices into verified mean/std/max caches, optionally pruning sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.data import FidoDataset
from fido_pipeline.enface.projection import normalize_robust
from fido_pipeline.training.semantic_mask_cache import SemanticMaskCache

NAMES = ("full_mean", "full_std", "full_max")


def project_slices(volume_dir: Path) -> np.ndarray:
    paths = tuple(sorted(volume_dir.glob("*.png")))
    if not paths:
        raise FileNotFoundError(f"no OCT slices in {volume_dir}")
    rows = []
    shape = None
    for path in paths:
        with Image.open(path) as image:
            scan = np.asarray(image.convert("L"), dtype=np.float32)
        if shape is None:
            shape = scan.shape
        elif scan.shape != shape:
            raise ValueError(f"inconsistent slice shape {scan.shape} != {shape}: {path}")
        rows.append((scan.mean(0), scan.std(0), scan.max(0)))
    raw = np.moveaxis(np.asarray(rows, dtype=np.float32), 1, 0)
    return np.stack([normalize_robust(channel) for channel in raw]).astype(np.float16)


def save_verified(path: Path, case_id: str, projections: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, case_id=np.asarray(case_id), projection_names=np.asarray(NAMES),
            projections=projections,
        )
    with np.load(temporary, allow_pickle=False) as archive:
        restored = archive["projections"]
        names = tuple(archive["projection_names"].tolist())
        restored_id = str(archive["case_id"])
    if restored_id != case_id or names != NAMES or restored.shape != projections.shape:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"cache verification failed for {case_id}")
    if not np.array_equal(restored, projections):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"cache data verification failed for {case_id}")
    temporary.replace(path)


def prune_volume_directory(volume_dir: Path) -> int:
    allowed = {path for path in volume_dir.glob("*.png")}
    segmentation = volume_dir / "Segmentation"
    if segmentation.is_dir():
        allowed.update(segmentation.glob("*.png"))
    encountered = {path for path in volume_dir.rglob("*") if path.is_file()}
    unexpected = encountered - allowed
    if unexpected:
        raise RuntimeError(f"refusing to prune unexpected files: {sorted(map(str, unexpected))}")
    released = sum(path.stat().st_size for path in allowed)
    for path in allowed:
        path.unlink()
    if segmentation.is_dir():
        segmentation.rmdir()
    volume_dir.rmdir()
    return released


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--mask-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delete-source", action="store_true")
    args = parser.parse_args()

    dataset = FidoDataset(args.raw)
    masks = SemanticMaskCache.load(args.mask_cache)
    mask_ids = set(masks.case_ids)
    references = tuple(ref for ref in dataset.references if ref.volume_dir.is_dir())
    if not references:
        raise RuntimeError("no remaining OCT volume directories found")
    released = written = 0
    for index, reference in enumerate(references, 1):
        if reference.case_id not in mask_ids:
            raise RuntimeError(f"semantic mask missing for {reference.case_id}; source retained")
        destination = args.output / reference.scenario / f"{reference.frame_id}.npz"
        if not destination.is_file():
            projections = project_slices(reference.volume_dir)
            save_verified(destination, reference.case_id, projections)
            written += destination.stat().st_size
        else:
            with np.load(destination, allow_pickle=False) as archive:
                if str(archive["case_id"]) != reference.case_id:
                    raise RuntimeError(f"existing cache belongs to another case: {destination}")
                if tuple(archive["projection_names"].tolist()) != NAMES:
                    raise RuntimeError(f"existing cache has incompatible channels: {destination}")
        if args.delete_source:
            released += prune_volume_directory(reference.volume_dir)
        print(
            f"[OCT projection migration] {index}/{len(references)} {reference.case_id} "
            f"cache={destination.stat().st_size / 2**20:.2f} MiB "
            f"released_total={released / 2**30:.2f} GiB",
            flush=True,
        )
    manifest = {
        "schema_version": 1, "projection_names": list(NAMES),
        "storage_dtype": "float16", "cases_processed": len(references),
        "new_cache_bytes": written, "source_bytes_released": released,
        "source_deleted": args.delete_source,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
