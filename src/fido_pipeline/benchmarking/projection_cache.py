"""Benchmark input from the cached mean/std/max OCT projections.

The raw OCT volumes are ~30 GB; ``scripts/cache_oct_projections_and_prune.py``
reduces each to its three en-face projections. These helpers let a benchmark
read that cache (falling back to the raw volume for frames that are not cached).
"""

from __future__ import annotations

from dataclasses import replace as dataclass_replace
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.data import FidoCase, FidoDataset, VolumeGeometry
from fido_pipeline.enface import ProjectionGenerator
from fido_pipeline.training.datasets import oct_projection_specs_from_names

CACHE_CHANNEL_NAMES = ("full_mean", "full_std", "full_max")


class ProjectionCacheFidoDataset:
    """Wraps FidoDataset; loads OCT input from a precomputed projection cache
    when present (e.g. after the raw volumes were pruned),
    computing it live from the raw volume otherwise. Either way the returned
    ``oct_volume`` is the (3,H,W) UNFLIPPED projection bank in
    CACHE_CHANNEL_NAMES order -- pair with PrecomputedOCTProjectionPreprocessor
    on the OCT mask provider(s), which applies the flip exactly once.
    """

    def __init__(self, raw_root, projection_cache: Path | None) -> None:
        self._dataset = FidoDataset(raw_root)
        self._cache_root = Path(projection_cache) if projection_cache else None
        self._specs = oct_projection_specs_from_names(CACHE_CHANNEL_NAMES)

    @property
    def references(self):
        return self._dataset.references

    def load(self, reference):
        cached_path = (
            None if self._cache_root is None
            else self._cache_root / reference.scenario / f"{reference.frame_id}.npz"
        )
        if cached_path is not None and cached_path.is_file():
            with np.load(cached_path, allow_pickle=False) as archive:
                stored_names = tuple(archive["projection_names"].tolist())
                projection = archive["projections"].astype(np.float32)
            if stored_names != CACHE_CHANNEL_NAMES:
                raise ValueError(f"unexpected cached channel order {stored_names} in {cached_path}")
            with Image.open(reference.microscope_path) as image:
                microscope = np.asarray(image.convert("RGB"), dtype=np.uint8)
            metadata, homography = FidoDataset._load_numerical(reference.numerical_path)
            return FidoCase(
                case_id=reference.case_id, oct_volume=projection, microscope_image=microscope,
                geometry=VolumeGeometry(
                    axis_order=("slow_scan", "axial", "fast_scan"), source=cached_path, expected_shape=None,
                ),
                ground_truth=homography,
                metadata={
                    "scenario": reference.scenario, "frame_id": reference.frame_id,
                    "numerical": metadata, "oct_source": "projection_cache",
                },
            )
        case = self._dataset.load(reference)  # raises normally if genuinely missing both
        projection = np.stack([
            ProjectionGenerator(spec).generate(case).image for spec in self._specs
        ]).astype(np.float32)
        return dataclass_replace(
            case, oct_volume=projection, metadata={**case.metadata, "oct_source": "live_projection"},
        )


def use_precomputed_oct_projections(pipeline) -> None:
    """Swap every OCT specialist's preprocessor for the passthrough-plus-flip
    variant that matches ProjectionCacheFidoDataset's (3,H,W) output."""
    # deployment imports benchmarking, so import it here, not at module level
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_mask_provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)

