"""Data contracts for deployable segmentation and registration inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class MaskPrediction:
    probability: np.ndarray
    mask: np.ndarray
    class_names: tuple[str, ...]
    source_to_mask: np.ndarray
    runtime_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        probability = np.asarray(self.probability, dtype=np.float32)
        mask = np.asarray(self.mask, dtype=bool)
        transform = np.asarray(self.source_to_mask, dtype=np.float64)
        if probability.ndim != 3 or probability.shape != mask.shape:
            raise ValueError("probability and mask must have identical CxHxW shapes")
        if probability.shape[0] != len(self.class_names):
            raise ValueError("class_names must match the probability channels")
        if transform.shape != (3, 3) or not np.isfinite(transform).all():
            raise ValueError("source_to_mask must be a finite 3x3 matrix")
        if not np.isfinite(probability).all():
            raise ValueError("probabilities must be finite")
        object.__setattr__(self, "probability", np.ascontiguousarray(np.clip(probability, 0, 1)))
        object.__setattr__(self, "mask", np.ascontiguousarray(mask))
        object.__setattr__(self, "class_names", tuple(self.class_names))
        object.__setattr__(self, "source_to_mask", transform)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))


@dataclass(slots=True)
class FidoPipelineResult:
    homography: np.ndarray
    success: bool
    runtime_ms: float
    fundus_mask: MaskPrediction | None = None
    oct_mask: MaskPrediction | None = None
    registration: Any | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
