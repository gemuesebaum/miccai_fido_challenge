"""Rotation-hypothesis search around any correspondence matcher."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .baseclass import Matcher, MatchResult


class RotationSearchMatcher(Matcher):
    """Run a matcher over rotated moving images and return the best hypothesis.

    Candidates are ranked lexicographically by the number of matches at or
    above ``confidence_threshold``, their confidence sum, then their median
    confidence. Winning moving points are transformed back to coordinates in
    the original unrotated image.
    """

    def __init__(
        self,
        matcher: Matcher,
        *,
        angles_degrees: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
        confidence_threshold: float = 0.85,
        interpolation: int = cv2.INTER_NEAREST,
        border_value: int | tuple[int, int, int] = 0,
    ) -> None:
        if not angles_degrees:
            raise ValueError("at least one rotation angle is required")
        if not np.isfinite(angles_degrees).all():
            raise ValueError("rotation angles must be finite")
        if not np.isfinite(confidence_threshold):
            raise ValueError("confidence_threshold must be finite")
        self.matcher = matcher
        self.angles_degrees = tuple(dict.fromkeys(float(angle) % 360 for angle in angles_degrees))
        self.confidence_threshold = float(confidence_threshold)
        self.interpolation = int(interpolation)
        self.border_value = border_value

    def match(
        self,
        fixed: NDArray[np.generic],
        moving: NDArray[np.generic],
    ) -> MatchResult:
        started = perf_counter()
        moving_array = np.asarray(moving)
        if moving_array.ndim not in (2, 3):
            raise ValueError("moving image must be HxW or HxWxC")
        height, width = moving_array.shape[:2]
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        candidates = []
        reports = []
        for angle in self.angles_degrees:
            rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                moving_array,
                rotation,
                (width, height),
                flags=self.interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=self.border_value,
            )
            result = self.matcher.match(fixed, rotated)
            confidence = np.asarray(result.confidence, dtype=np.float32).reshape(-1)
            high = np.isfinite(confidence) & (confidence >= self.confidence_threshold)
            high_confidence = confidence[high]
            rank = (
                int(high.sum()),
                float(high_confidence.sum()) if len(high_confidence) else 0.0,
                float(np.median(high_confidence)) if len(high_confidence) else float("-inf"),
            )
            reports.append({
                "angle_degrees": angle,
                "total_correspondences": len(confidence),
                "high_confidence_count": rank[0],
                "high_confidence_sum": rank[1],
                "high_confidence_median": None if not len(high_confidence) else rank[2],
                "runtime_ms": result.runtime_ms,
            })
            candidates.append((rank, angle, rotation, result))

        _, selected_angle, selected_rotation, selected = max(
            candidates, key=lambda candidate: candidate[0]
        )
        inverse = cv2.invertAffineTransform(selected_rotation)
        restored_moving = cv2.transform(
            np.asarray(selected.points_moving, dtype=np.float32)[None], inverse
        )[0]
        return MatchResult(
            points_fixed=np.ascontiguousarray(selected.points_fixed, dtype=np.float32),
            points_moving=np.ascontiguousarray(restored_moving, dtype=np.float32),
            confidence=np.ascontiguousarray(selected.confidence, dtype=np.float32),
            method=f"rotation_search_{selected.method}",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                **selected.diagnostics,
                "selected_rotation_degrees": selected_angle,
                "rotation_confidence_threshold": self.confidence_threshold,
                "rotation_candidates": reports,
                "selected_match_runtime_ms": selected.runtime_ms,
            },
        )
