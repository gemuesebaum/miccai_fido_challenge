"""Composable correspondence filters."""

from __future__ import annotations

import numpy as np

from fido_pipeline.matching import MatchResult

from .baseclass import CorrespondenceFilter


class CorrespondenceFilterChain(CorrespondenceFilter):
    def __init__(self, filters: list[CorrespondenceFilter] | tuple[CorrespondenceFilter, ...]) -> None:
        self.filters = tuple(filters)

    def filter(self, correspondences: MatchResult) -> MatchResult:
        for stage in self.filters:
            correspondences = stage.filter(correspondences)
        return correspondences


class PassThroughCorrespondenceFilter(CorrespondenceFilter):
    def filter(self, correspondences: MatchResult) -> MatchResult:
        return correspondences


class TopFractionCorrespondenceFilter(CorrespondenceFilter):
    def __init__(self, fraction: float = 0.2, *, minimum_count: int = 4) -> None:
        if not 0 < fraction <= 1 or minimum_count < 4:
            raise ValueError("fraction must be in (0,1] and minimum_count at least four")
        self.fraction = float(fraction)
        self.minimum_count = int(minimum_count)

    def filter(self, correspondences: MatchResult) -> MatchResult:
        confidence = np.asarray(correspondences.confidence).reshape(-1)
        valid = np.flatnonzero(
            np.isfinite(confidence)
            & np.isfinite(correspondences.points_fixed).all(axis=1)
            & np.isfinite(correspondences.points_moving).all(axis=1)
        )
        count = min(len(valid), max(self.minimum_count, int(np.ceil(len(valid) * self.fraction))))
        keep = valid[np.argsort(-confidence[valid], kind="stable")[:count]]
        return MatchResult(
            points_fixed=np.ascontiguousarray(correspondences.points_fixed[keep]),
            points_moving=np.ascontiguousarray(correspondences.points_moving[keep]),
            confidence=np.ascontiguousarray(confidence[keep], dtype=np.float32),
            method=f"{correspondences.method}_top_{self.fraction:g}",
            runtime_ms=correspondences.runtime_ms,
            diagnostics={
                **correspondences.diagnostics,
                "top_fraction": self.fraction,
                "pre_filter_count": len(confidence),
                "retained_count": len(keep),
                "rejected_count": len(confidence) - len(keep),
            },
        )
