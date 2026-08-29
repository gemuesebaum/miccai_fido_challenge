"""Fallback policies and candidate selection."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from fido_pipeline.registration import RegistrationResult

from .baseclass import CandidateSelector, FallbackPolicy
from .models import MaskPair, PipelineContext


class NeverFallback(FallbackPolicy):
    def should_run(self, context: PipelineContext, remaining_ms: float | None) -> bool:
        return False


class QualityThresholdFallback(FallbackPolicy):
    """Trigger when RoMa median or final Dice is below a learned threshold."""

    def __init__(
        self,
        *,
        minimum_median_confidence: float | None = None,
        minimum_final_dice: float | None = None,
        minimum_remaining_ms: float = 0.0,
    ) -> None:
        self.minimum_median_confidence = minimum_median_confidence
        self.minimum_final_dice = minimum_final_dice
        self.minimum_remaining_ms = float(minimum_remaining_ms)

    def should_run(self, context: PipelineContext, remaining_ms: float | None) -> bool:
        if remaining_ms is not None and remaining_ms < self.minimum_remaining_ms:
            return False
        if context.initial is None or not context.initial.success:
            return True
        if self.minimum_median_confidence is not None and context.correspondences is not None:
            value = context.correspondences.diagnostics.get("selected_median_confidence")
            if value is None or float(value) < self.minimum_median_confidence:
                return True
        if self.minimum_final_dice is not None and context.primary is not None:
            value = context.primary.diagnostics.get("mean_dice_after")
            if value is None or float(value) < self.minimum_final_dice:
                return True
        return False


class FinalDiceCandidateSelector(CandidateSelector):
    """Choose maximum final Dice after rejecting obviously degenerate warps."""

    def __init__(self, *, minimum_area_ratio: float = 1e-3, maximum_area_ratio: float = 4.0) -> None:
        self.minimum_area_ratio = float(minimum_area_ratio)
        self.maximum_area_ratio = float(maximum_area_ratio)

    def select(self, pair: MaskPair, candidates: Sequence[RegistrationResult]) -> RegistrationResult:
        if not candidates:
            raise ValueError("at least one homography candidate is required")

        def rank(candidate):
            plausible = self._plausible(pair, candidate)
            dice = candidate.diagnostics.get("mean_dice_after", float("-inf"))
            return (int(candidate.success and plausible), float(dice))

        return max(candidates, key=rank)

    def _plausible(self, pair: MaskPair, candidate: RegistrationResult) -> bool:
        matrix = np.asarray(candidate.homography, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return False
        moving_height, moving_width = pair.metadata.get("matching_moving_shape", pair.moving.shape[1:])
        fixed_height, fixed_width = pair.fixed.shape[1:]
        corners = np.array(
            [[[0, 0], [moving_width, 0], [moving_width, moving_height], [0, moving_height]]],
            dtype=np.float32,
        )
        projected = cv2.perspectiveTransform(corners, matrix)[0]
        if not np.isfinite(projected).all() or not cv2.isContourConvex(projected.astype(np.float32)):
            return False
        ratio = abs(cv2.contourArea(projected.astype(np.float32))) / (fixed_height * fixed_width)
        return self.minimum_area_ratio <= ratio <= self.maximum_area_ratio
