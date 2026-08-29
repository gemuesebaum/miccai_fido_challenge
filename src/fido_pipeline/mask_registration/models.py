"""Data contracts for mask-only registration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fido_pipeline.matching import MatchResult
from fido_pipeline.registration import RegistrationResult


@dataclass(frozen=True, slots=True)
class MaskPair:
    fixed: NDArray[np.float32]
    moving: NDArray[np.float32]
    class_names: tuple[str, ...]
    case_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fixed = self._validate(self.fixed, "fixed")
        moving = self._validate(self.moving, "moving")
        if fixed.shape[0] != moving.shape[0] or fixed.shape[0] != len(self.class_names):
            raise ValueError("fixed, moving, and class_names must have the same class count")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be unique")
        object.__setattr__(self, "fixed", fixed)
        object.__setattr__(self, "moving", moving)
        object.__setattr__(self, "class_names", tuple(self.class_names))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @staticmethod
    def _validate(value, name) -> NDArray[np.float32]:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 3 or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a finite CxHxW tensor")
        if float(array.max(initial=0)) > 1 or float(array.min(initial=0)) < 0:
            raise ValueError(f"{name} probabilities must be in [0,1]")
        return np.ascontiguousarray(array)

    @property
    def active_class_indices(self) -> tuple[int, ...]:
        return tuple(self.metadata.get("active_class_indices", range(len(self.class_names))))

    def updated(self, **changes) -> "MaskPair":
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class ImagePair:
    fixed: NDArray[np.generic]
    moving: NDArray[np.generic]


@dataclass(frozen=True, slots=True)
class AugmentedImagePair:
    name: str
    images: ImagePair
    fixed_original_to_augmented: NDArray[np.float64]
    moving_original_to_augmented: NDArray[np.float64]


@dataclass(slots=True)
class PipelineContext:
    pair: MaskPair
    correspondences: MatchResult | None = None
    filtered_correspondences: MatchResult | None = None
    initial: RegistrationResult | None = None
    primary: RegistrationResult | None = None
    elapsed_ms: float = 0.0


@dataclass(slots=True)
class MaskRegistrationResult:
    homography: NDArray[np.float64]
    success: bool
    method: str
    runtime_ms: float
    processed_pair: MaskPair
    correspondences: MatchResult | None
    filtered_correspondences: MatchResult | None
    initial: RegistrationResult | None
    candidates: list[RegistrationResult]
    diagnostics: dict[str, Any] = field(default_factory=dict)
