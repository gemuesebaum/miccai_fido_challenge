"""Composable correspondence providers used by registration pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from .baseclass import MatchResult, Matcher


class CorrespondenceProvider(ABC):
    """Convert a fixed/moving image pair into pixel correspondences."""

    @abstractmethod
    def provide(
        self, fixed: NDArray[np.generic], moving: NDArray[np.generic]
    ) -> MatchResult:
        """Return fixed and moving xy coordinates."""


class MatcherCorrespondenceProvider(CorrespondenceProvider):
    """Expose any project matcher through the pipeline provider contract."""

    def __init__(self, matcher: Matcher) -> None:
        self.matcher = matcher

    def provide(
        self, fixed: NDArray[np.generic], moving: NDArray[np.generic]
    ) -> MatchResult:
        return self.matcher.match(fixed, moving)
