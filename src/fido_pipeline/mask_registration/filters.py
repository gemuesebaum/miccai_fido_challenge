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


class SphereExclusionCorrespondenceFilter(CorrespondenceFilter):
    """Confidence-prioritized spatial thinning via sphere exclusion.

    Processes correspondences in descending-confidence order and greedily
    keeps a point unless it falls within ``radius_px`` of an
    already-kept point -- so the highest-confidence point in any local
    cluster always survives, and only near-duplicates of already-kept
    points get dropped. Unlike ``TopFractionCorrespondenceFilter`` (a plain
    top-N truncation), this explicitly favors spatial diversity: RoMa's
    dense correspondences within a tight tool crop are often heavily
    clustered on one edge, and top-N-by-confidence alone can keep N
    near-duplicates of the same point rather than a well-spread set.

    The radius itself is not a fixed parameter -- it is searched
    (exponential bracketing then binary search) for the *smallest* radius
    whose resulting selection is <= ``max_points``, so as little diversity
    as necessary is sacrificed to hit the budget rather than an arbitrary
    fixed exclusion distance.

    Exploratory, purpose-built for the tool_only/generic_tool_fallback
    correspondence chain -- fitting a similarity transform there is only
    4 DOF (rotation + uniform scale + translation), so it needs only a
    handful of well-distributed points, and a smaller, cleaner input may
    make the robust estimator's job easier than handing it hundreds of
    correlated points. Not wired into any default branch; opt in
    explicitly per experiment.
    """

    def __init__(
        self, *, max_points: int = 60, minimum_count: int = 4,
        initial_radius_px: float = 2.0, maximum_radius_px: float = 2048.0,
        radius_tolerance_px: float = 1.0,
    ) -> None:
        if max_points < minimum_count or minimum_count < 2:
            raise ValueError("max_points must be >= minimum_count >= 2")
        self.max_points = int(max_points)
        self.minimum_count = int(minimum_count)
        self.initial_radius_px = float(initial_radius_px)
        self.maximum_radius_px = float(maximum_radius_px)
        self.radius_tolerance_px = float(radius_tolerance_px)

    @staticmethod
    def _select(points: np.ndarray, order: np.ndarray, radius: float) -> list[int]:
        """Greedy sphere exclusion over ``order`` (descending-confidence
        indices into ``points``); returns the kept indices, in that order."""
        selected: list[int] = []
        selected_points = np.empty((0, 2), dtype=points.dtype)
        for index in order:
            point = points[index]
            if selected_points.shape[0] and radius > 0:
                if np.hypot(*(selected_points - point).T).min() < radius:
                    continue
            selected.append(int(index))
            selected_points = np.vstack([selected_points, point])
        return selected

    def filter(self, correspondences: MatchResult) -> MatchResult:
        confidence = np.asarray(correspondences.confidence).reshape(-1)
        valid = np.flatnonzero(
            np.isfinite(confidence)
            & np.isfinite(correspondences.points_fixed).all(axis=1)
            & np.isfinite(correspondences.points_moving).all(axis=1)
        )
        if len(valid) <= self.max_points:
            return correspondences
        order = valid[np.argsort(-confidence[valid], kind="stable")]
        points = np.asarray(correspondences.points_fixed, dtype=np.float64)

        low, high = 0.0, self.initial_radius_px
        while len(self._select(points, order, high)) > self.max_points:
            high *= 2.0
            if high >= self.maximum_radius_px:
                high = self.maximum_radius_px
                break
        for _ in range(40):
            if high - low < self.radius_tolerance_px:
                break
            mid = (low + high) / 2.0
            if len(self._select(points, order, mid)) <= self.max_points:
                high = mid
            else:
                low = mid

        selection = self._select(points, order, high)
        if len(selection) < self.minimum_count:
            # Exclusion overshot (pathologically tight point cloud even at
            # the radius cap) -- fall back to plain top-confidence so the
            # downstream estimator still gets its required minimum.
            selection = list(order[: max(self.minimum_count, self.max_points)])
        keep = np.array(selection[: self.max_points], dtype=np.int64)
        return MatchResult(
            points_fixed=np.ascontiguousarray(correspondences.points_fixed[keep]),
            points_moving=np.ascontiguousarray(correspondences.points_moving[keep]),
            confidence=np.ascontiguousarray(confidence[keep], dtype=np.float32),
            method=f"{correspondences.method}_sphere_exclusion_n{self.max_points}",
            runtime_ms=correspondences.runtime_ms,
            diagnostics={
                **correspondences.diagnostics,
                "sphere_exclusion_filter": {
                    "max_points": self.max_points,
                    "pre_filter_count": len(confidence),
                    "retained_count": len(keep),
                    "achieved_radius_px": float(high),
                },
            },
        )
