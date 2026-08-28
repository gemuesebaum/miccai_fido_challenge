"""Structural-OCT projections designed to expose vessel-shadow evidence."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from fido_pipeline.data import FidoCase
from .baseclass import EnfaceGenerator, EnfaceResult
from .projection import normalize_robust

ShadowMode = Literal["surface_shadow", "surface_contrast", "slab_dark", "attenuation_ratio"]


@dataclass(frozen=True, slots=True)
class ShadowProjectionSpec:
    name: str
    mode: ShadowMode
    start: int = 4
    stop: int = 64
    slab_start: float = 0.45
    slab_stop: float = 0.90
    background_sigma: float = 9.0


class ShadowProjectionGenerator(EnfaceGenerator):
    """Generate a soft shadow score where larger values indicate dark columns."""

    def __init__(self, spec: ShadowProjectionSpec) -> None:
        self.spec = spec

    def generate(self, case: FidoCase) -> EnfaceResult:
        started = perf_counter()
        volume = np.moveaxis(case.oct_volume.astype(np.float32), case.geometry.axial_axis, 0)
        depth = volume.shape[0]
        if self.spec.mode.startswith("surface_"):
            projected, surface = self._surface_projection(volume)
        else:
            projected, surface = self._fixed_projection(volume)
        image = normalize_robust(projected)
        return EnfaceResult(
            image=np.ascontiguousarray(image, dtype=np.float32),
            method=self.spec.name,
            source_shape=tuple(case.oct_volume.shape),
            transform_to_volume=np.eye(3, dtype=np.float64),
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "mode": self.spec.mode,
                "surface_median": None if surface is None else float(np.median(surface)),
                "offsets": (self.spec.start, self.spec.stop),
                "slab_fraction": (self.spec.slab_start, self.spec.slab_stop),
                "axial_depth": depth,
            },
        )

    def _surface_projection(self, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        depth = volume.shape[0]
        # A short axial box filter makes the brightest retinal interface more stable.
        padded = np.pad(volume, ((2, 2), (0, 0), (0, 0)), mode="edge")
        cumulative = np.concatenate(
            (np.zeros_like(padded[:1]), np.cumsum(padded, axis=0, dtype=np.float32)),
            axis=0,
        )
        smooth = (cumulative[5:] - cumulative[:-5]) / 5.0
        surface = np.argmax(smooth, axis=0)
        offsets = np.arange(self.spec.start, self.spec.stop, dtype=np.int32)
        indices = np.clip(surface[None] + offsets[:, None, None], 0, depth - 1)
        below = np.take_along_axis(volume, indices, axis=0)
        attenuation = below.mean(axis=0)
        shadow = -attenuation
        if self.spec.mode == "surface_contrast":
            sigma = max(float(self.spec.background_sigma), 0.1)
            background = cv2.GaussianBlur(
                attenuation, (0, 0), sigmaX=sigma, sigmaY=sigma
            )
            shadow = background - attenuation
        return shadow, surface

    def _fixed_projection(self, volume: np.ndarray) -> tuple[np.ndarray, None]:
        depth = volume.shape[0]
        start = min(int(self.spec.slab_start * depth), depth - 1)
        stop = min(max(int(self.spec.slab_stop * depth), start + 1), depth)
        slab = volume[start:stop]
        if self.spec.mode == "slab_dark":
            return -np.percentile(slab, 15, axis=0), None
        split = max(1, len(slab) // 3)
        upper = slab[:split].mean(axis=0)
        lower = slab[-split:].mean(axis=0)
        return (upper - lower) / (upper + lower + 1e-3), None


class ShadowProjectionBank:
    DEFAULT_SPECS = (
        ShadowProjectionSpec("shadow_surface_4_48", "surface_shadow", 4, 48),
        ShadowProjectionSpec("shadow_surface_8_72", "surface_shadow", 8, 72),
        ShadowProjectionSpec("shadow_surface_16_96", "surface_shadow", 16, 96),
        ShadowProjectionSpec("shadow_contrast_4_48", "surface_contrast", 4, 48, background_sigma=7),
        ShadowProjectionSpec("shadow_contrast_8_72", "surface_contrast", 8, 72, background_sigma=13),
        ShadowProjectionSpec("shadow_slab_dark_45_90", "slab_dark", slab_start=0.45, slab_stop=0.90),
        ShadowProjectionSpec("shadow_attenuation_30_90", "attenuation_ratio", slab_start=0.30, slab_stop=0.90),
    )

    def __init__(self, specs: tuple[ShadowProjectionSpec, ...] | None = None) -> None:
        self.specs = specs or self.DEFAULT_SPECS

    def generate(self, case: FidoCase) -> list[EnfaceResult]:
        return [ShadowProjectionGenerator(spec).generate(case) for spec in self.specs]
