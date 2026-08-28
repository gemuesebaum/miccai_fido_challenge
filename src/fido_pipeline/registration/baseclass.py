"""Contracts only; estimation and mask refinement are later iterations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fido_pipeline.matching.baseclass import MatchResult


@dataclass(slots=True)
class RegistrationResult:
    homography: NDArray[np.float64]
    method: str
    runtime_ms: float
    success: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


class TransformEstimator(ABC):
    @abstractmethod
    def estimate(self, matches: MatchResult) -> RegistrationResult:
        """Estimate a moving-to-fixed homography from correspondences."""


class TransformRefiner(ABC):
    @abstractmethod
    def refine(
        self,
        initial: RegistrationResult,
        fixed: NDArray[np.generic],
        moving: NDArray[np.generic],
    ) -> RegistrationResult:
        """Refine a homography using image or mask agreement."""

