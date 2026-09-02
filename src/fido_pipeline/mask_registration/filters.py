"""Composable correspondence filters."""

from __future__ import annotations

import numpy as np
import cv2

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


class SemanticEndpointEvidenceFilter(CorrespondenceFilter):
    """Keep matches whose two endpoints have compatible semantic evidence.

    ``radius_px=0`` requires points to lie directly inside the thresholded
    masks. A positive radius dilates each class independently before testing.
    """

    def __init__(
        self, *, radius_px: int = 8, threshold: float = 0.5,
        require_same_class: bool = True, minimum_count: int = 4,
    ) -> None:
        if radius_px < 0 or not 0 <= threshold <= 1 or minimum_count < 4:
            raise ValueError("invalid endpoint-evidence filter configuration")
        self.radius_px = int(radius_px)
        self.threshold = float(threshold)
        self.require_same_class = bool(require_same_class)
        self.minimum_count = int(minimum_count)

    def filter(self, correspondences: MatchResult) -> MatchResult:
        raise ValueError("SemanticEndpointEvidenceFilter requires a MaskPair")

    def filter_for_pair(self, correspondences: MatchResult, pair) -> MatchResult:
        fixed = self._evidence(pair.fixed, pair.active_class_indices)
        moving_shape = correspondences.diagnostics.get("moving_shape")
        moving = pair.moving
        if moving_shape is not None and tuple(moving.shape[-2:]) != tuple(moving_shape[:2]):
            height, width = map(int, moving_shape[:2])
            moving = np.stack([
                cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR)
                for channel in moving
            ])
        moving = self._evidence(moving, pair.active_class_indices)

        fixed_support = self._sample(fixed, correspondences.points_fixed)
        moving_support = self._sample(moving, correspondences.points_moving)
        fixed_any = fixed_support.any(axis=1)
        moving_any = moving_support.any(axis=1)
        semantic_agreement = (fixed_support & moving_support).any(axis=1)
        keep_mask = fixed_any & moving_any
        if self.require_same_class:
            keep_mask &= semantic_agreement
        keep = np.flatnonzero(keep_mask)
        if len(keep) < self.minimum_count:
            raise ValueError(
                f"endpoint evidence retained only {len(keep)} correspondences "
                f"(minimum={self.minimum_count}, radius={self.radius_px}px)"
            )
        fixed_missing = ~fixed_any
        moving_missing = fixed_any & ~moving_any
        mismatch = fixed_any & moving_any & ~semantic_agreement
        kept_by_class = {
            pair.class_names[index]: int(np.count_nonzero(
                keep_mask & fixed_support[:, local] & moving_support[:, local]
            ))
            for local, index in enumerate(pair.active_class_indices)
        }
        confidence = np.asarray(correspondences.confidence, dtype=np.float32)
        diagnostics = {
            **correspondences.diagnostics,
            "endpoint_evidence_filter": {
                "mode": "same_class" if self.require_same_class else "foreground_union",
                "radius_px": self.radius_px,
                "threshold": self.threshold,
                "input_count": len(confidence),
                "retained_count": len(keep),
                "rejected_count": len(confidence) - len(keep),
                "rejected_no_fixed_evidence": int(fixed_missing.sum()),
                "rejected_no_moving_evidence": int(moving_missing.sum()),
                "rejected_semantic_mismatch": int(mismatch.sum()),
                "kept_by_class": kept_by_class,
                "active_classes": tuple(
                    pair.class_names[index] for index in pair.active_class_indices
                ),
            },
        }
        return MatchResult(
            points_fixed=np.ascontiguousarray(correspondences.points_fixed[keep]),
            points_moving=np.ascontiguousarray(correspondences.points_moving[keep]),
            confidence=np.ascontiguousarray(confidence[keep]),
            method=f"{correspondences.method}_semantic_evidence_r{self.radius_px}",
            runtime_ms=correspondences.runtime_ms,
            diagnostics=diagnostics,
        )

    def _evidence(self, probabilities, active_indices):
        masks = np.asarray(probabilities[list(active_indices)] >= self.threshold, np.uint8)
        if self.radius_px:
            size = self.radius_px * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            masks = np.stack([cv2.dilate(mask, kernel) for mask in masks])
        return masks.astype(bool)

    @staticmethod
    def _sample(masks, points):
        height, width = masks.shape[-2:]
        points = np.asarray(points)
        finite = np.isfinite(points).all(axis=1)
        x = np.zeros(len(points), dtype=np.int64)
        y = np.zeros(len(points), dtype=np.int64)
        x[finite] = np.rint(points[finite, 0]).astype(np.int64)
        y[finite] = np.rint(points[finite, 1]).astype(np.int64)
        valid = finite & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        result = np.zeros((len(points), len(masks)), dtype=bool)
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices):
            result[valid_indices] = masks[:, y[valid_indices], x[valid_indices]].T
        return result
