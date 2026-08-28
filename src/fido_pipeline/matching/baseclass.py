"""Contracts only; RoMaV2 and LightGlue adapters are added after en-face validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class MatchResult:
    points_fixed: NDArray[np.float32]
    points_moving: NDArray[np.float32]
    confidence: NDArray[np.float32]
    method: str
    runtime_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class Matcher(ABC):
    @abstractmethod
    def match(self, fixed: NDArray[np.generic], moving: NDArray[np.generic]) -> MatchResult:
        """Return corresponding xy coordinates in the two input images."""

