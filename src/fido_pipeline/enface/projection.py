from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from fido_pipeline.data.models import FidoCase
from .baseclass import EnfaceGenerator, EnfaceResult

ProjectionMode = Literal[
    "mean", "median", "min", "max", "std", "percentile",
    "depth_gradient_mean", "depth_gradient_max",
]
BScanNormalizationMode = Literal["none", "robust_offset"]


@dataclass(frozen=True, slots=True)
class ProjectionSpec:
    name: str
    mode: ProjectionMode
    depth_start: float = 0.0
    depth_stop: float = 1.0
    percentile: float = 10.0
    invert: bool = False
    clahe: bool = False
    bscan_normalization: BScanNormalizationMode = "none"
    bscan_smoothing_sigma: float = 2.0

    def __post_init__(self) -> None:
        if not 0 <= self.depth_start < self.depth_stop <= 1:
            raise ValueError("depth interval must satisfy 0 <= start < stop <= 1")
        if self.mode == "percentile" and not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be in [0, 100]")
        if self.bscan_normalization not in ("none", "robust_offset"):
            raise ValueError("bscan_normalization must be 'none' or 'robust_offset'")
        if self.bscan_smoothing_sigma <= 0:
            raise ValueError("bscan_smoothing_sigma must be positive")


def normalize_robust(image: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(image, (low, high))
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image.astype(np.float32) - lo) / (hi - lo), 0, 1).astype(np.float32)


class ProjectionGenerator(EnfaceGenerator):
    def __init__(self, spec: ProjectionSpec):
        self.spec = spec

    def generate(self, case: FidoCase) -> EnfaceResult:
        started = perf_counter()
        volume = case.oct_volume.astype(np.float32, copy=False)
        axial_axis = case.geometry.axial_axis
        bscan_diagnostics: dict[str, object] = {
            "bscan_normalization": self.spec.bscan_normalization,
        }
        if self.spec.bscan_normalization == "robust_offset":
            volume, bscan_diagnostics = self._robust_bscan_offset_correction(
                volume, case.geometry.axis_order
            )
        depth = volume.shape[axial_axis]
        start = min(int(np.floor(self.spec.depth_start * depth)), depth - 1)
        stop = min(max(int(np.ceil(self.spec.depth_stop * depth)), start + 1), depth)
        slab = np.take(volume, np.arange(start, stop), axis=axial_axis).astype(np.float32, copy=False)

        if self.spec.mode == "mean":
            projected = slab.mean(axis=axial_axis)
        elif self.spec.mode == "median":
            projected = np.median(slab, axis=axial_axis)
        elif self.spec.mode == "min":
            projected = slab.min(axis=axial_axis)
        elif self.spec.mode == "max":
            projected = slab.max(axis=axial_axis)
        elif self.spec.mode == "std":
            projected = slab.std(axis=axial_axis)
        elif self.spec.mode == "percentile":
            projected = np.percentile(slab, self.spec.percentile, axis=axial_axis)
        elif self.spec.mode == "depth_gradient_mean":
            projected = np.zeros(tuple(slab.shape[index] for index in range(3) if index != axial_axis), dtype=np.float32) if slab.shape[axial_axis] < 2 else np.abs(np.diff(slab, axis=axial_axis)).mean(axis=axial_axis)
        else:
            projected = np.zeros(tuple(slab.shape[index] for index in range(3) if index != axial_axis), dtype=np.float32) if slab.shape[axial_axis] < 2 else np.abs(np.diff(slab, axis=axial_axis)).max(axis=axial_axis)

        image = normalize_robust(projected)
        if self.spec.invert:
            image = 1.0 - image
        if self.spec.clahe:
            image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
                np.round(image * 255).astype(np.uint8)
            ).astype(np.float32) / 255.0

        return EnfaceResult(
            image=np.ascontiguousarray(image, dtype=np.float32),
            method=self.spec.name,
            source_shape=tuple(int(v) for v in volume.shape),
            transform_to_volume=np.eye(3, dtype=np.float64),
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "mode": self.spec.mode,
                "axial_axis": axial_axis,
                "axial_indices": (start, stop),
                "axis_order": case.geometry.axis_order,
                **bscan_diagnostics,
            },
        )

    def _robust_bscan_offset_correction(
        self, volume: np.ndarray, axis_order: tuple[str, str, str]
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Remove only slice-wide brightness offsets along the slow-scan axis."""
        slow_axis = axis_order.index("slow_scan") if "slow_scan" in axis_order else next(
            axis for axis in range(3) if axis != axis_order.index("axial")
        ) if "axial" in axis_order else 1
        arranged = np.moveaxis(volume, slow_axis, 0)
        # Ignore the darkest global tail, which is commonly empty background.
        foreground_floor = float(np.percentile(arranged, 20))
        locations = np.empty(len(arranged), dtype=np.float32)
        for index, bscan in enumerate(arranged):
            foreground = bscan[bscan > foreground_floor]
            locations[index] = np.median(foreground) if foreground.size else np.median(bscan)

        sigma = self.spec.bscan_smoothing_sigma
        radius = max(1, int(np.ceil(3 * sigma)))
        coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (coordinates / sigma) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(locations, radius, mode="reflect")
        baseline = np.convolve(padded, kernel, mode="valid").astype(np.float32)
        offsets = baseline - locations
        reshape = (len(offsets),) + (1,) * (arranged.ndim - 1)
        corrected = arranged + offsets.reshape(reshape)
        corrected = np.moveaxis(corrected, 0, slow_axis)
        return corrected, {
            "bscan_normalization": "robust_offset",
            "bscan_axis": slow_axis,
            "bscan_smoothing_sigma": sigma,
            "bscan_foreground_floor": foreground_floor,
            "bscan_location_before": locations,
            "bscan_location_baseline": baseline,
            "bscan_offset_min": float(offsets.min()),
            "bscan_offset_max": float(offsets.max()),
        }


class ProjectionBank:
    DEFAULT_SPECS = (
        ProjectionSpec("full_mean", "mean"),
        ProjectionSpec("full_median", "median"),
        ProjectionSpec("full_min", "min", invert=True),
        ProjectionSpec("full_max", "max"),
        ProjectionSpec("full_std", "std"),
        ProjectionSpec("p10_shadow", "percentile", percentile=10, invert=True),
        ProjectionSpec("depth_gradient_mean", "depth_gradient_mean"),
        ProjectionSpec("depth_gradient_max", "depth_gradient_max"),
        ProjectionSpec("slab_25_50_mean", "mean", 0.25, 0.50),
        ProjectionSpec("slab_50_75_mean", "mean", 0.50, 0.75),
        ProjectionSpec("slab_75_100_p10", "percentile", 0.75, 1.0, 10, True),
    )

    def __init__(self, specs: tuple[ProjectionSpec, ...] | None = None):
        self.specs = specs or self.DEFAULT_SPECS

    def generate(self, case: FidoCase) -> list[EnfaceResult]:
        return [ProjectionGenerator(spec).generate(case) for spec in self.specs]
