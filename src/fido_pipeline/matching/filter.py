"""Optional correspondence filtering stages."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .baseclass import MatchResult


class CorrespondenceFilter(ABC):
    @abstractmethod
    def filter(self, matches: MatchResult) -> MatchResult:
        """Return the correspondences retained for transform estimation."""


class PassThroughCorrespondenceFilter(CorrespondenceFilter):
    """Retain every correspondence unchanged."""

    def filter(self, matches: MatchResult) -> MatchResult:
        return matches


class ConfidenceThresholdCorrespondenceFilter(CorrespondenceFilter):
    """Retain matches whose confidence is at least ``threshold``."""

    def __init__(self, threshold: float) -> None:
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")
        self.threshold = float(threshold)

    def filter(self, matches: MatchResult) -> MatchResult:
        confidence = np.asarray(matches.confidence).reshape(-1)
        if not (
            len(matches.points_fixed) == len(matches.points_moving) == len(confidence)
        ):
            raise ValueError("match coordinate and confidence counts must agree")
        keep = np.isfinite(confidence) & (confidence >= self.threshold)
        retained = int(keep.sum())
        return MatchResult(
            points_fixed=np.ascontiguousarray(matches.points_fixed[keep]),
            points_moving=np.ascontiguousarray(matches.points_moving[keep]),
            confidence=np.ascontiguousarray(confidence[keep], dtype=np.float32),
            method=f"{matches.method}_confidence_ge_{self.threshold:g}",
            runtime_ms=matches.runtime_ms,
            diagnostics={
                **matches.diagnostics,
                "confidence_filter_threshold": self.threshold,
                "pre_filter_count": len(confidence),
                "retained_count": retained,
                "rejected_count": len(confidence) - retained,
            },
        )
