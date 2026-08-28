from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fido_pipeline.data.models import FidoCase


@dataclass(slots=True)
class EnfaceResult:
    image: NDArray[np.float32]
    method: str
    source_shape: tuple[int, int, int]
    transform_to_volume: NDArray[np.float64]
    runtime_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image.ndim != 2 or self.image.dtype != np.float32:
            raise ValueError("EnfaceResult.image must be a H×W float32 array")
        if self.transform_to_volume.shape != (3, 3):
            raise ValueError("transform_to_volume must be 3×3")
        if not np.isfinite(self.image).all():
            raise ValueError("en-face image contains non-finite values")


class EnfaceGenerator(ABC):
    @abstractmethod
    def generate(self, case: FidoCase) -> EnfaceResult:
        """Generate one canonical en-face representation."""

