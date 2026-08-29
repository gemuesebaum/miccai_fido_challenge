"""TTA-aware correspondence providers."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from fido_pipeline.matching import MatchResult, Matcher

from .baseclass import CorrespondenceProvider, MaskRepresentationBuilder, TestTimeAugmentation
from .models import AugmentedImagePair, MaskPair


class MedianConfidenceSelector:
    @staticmethod
    def score(result: MatchResult) -> float:
        confidence = np.asarray(result.confidence, dtype=np.float64)
        finite = confidence[np.isfinite(confidence)]
        return float(np.median(finite)) if len(finite) else float("-inf")


class RoMaTestTimeAugmentationProvider(CorrespondenceProvider):
    """Screen TTA hypotheses with a fast matcher and optionally confirm precisely."""

    def __init__(
        self,
        *,
        representation: MaskRepresentationBuilder,
        augmentation: TestTimeAugmentation,
        turbo_matcher: Matcher,
        precise_matcher: Matcher | None = None,
        use_precise_only_if_median_improves: bool = True,
    ) -> None:
        self.representation = representation
        self.augmentation = augmentation
        self.turbo_matcher = turbo_matcher
        self.precise_matcher = precise_matcher
        self.use_precise_only_if_median_improves = bool(use_precise_only_if_median_improves)

    def provide(self, pair: MaskPair) -> MatchResult:
        started = perf_counter()
        images = self.representation.build(pair)
        hypotheses = tuple(self.augmentation.generate(images))
        if not hypotheses:
            raise ValueError("test-time augmentation produced no hypotheses")
        turbo_results = []
        reports = []
        for hypothesis in hypotheses:
            augmented = self.turbo_matcher.match(
                hypothesis.images.fixed, hypothesis.images.moving
            )
            restored = self._restore(augmented, hypothesis)
            median = MedianConfidenceSelector.score(restored)
            turbo_results.append((median, hypothesis, restored))
            reports.append({
                "name": hypothesis.name,
                "median_confidence": median,
                "correspondence_count": len(restored.confidence),
                "runtime_ms": restored.runtime_ms,
            })
        turbo_median, selected_hypothesis, turbo = max(turbo_results, key=lambda item: item[0])
        selected = turbo
        precise_median = None
        if self.precise_matcher is not None:
            precise_augmented = self.precise_matcher.match(
                selected_hypothesis.images.fixed, selected_hypothesis.images.moving
            )
            precise = self._restore(precise_augmented, selected_hypothesis)
            precise_median = MedianConfidenceSelector.score(precise)
            if not self.use_precise_only_if_median_improves or precise_median > turbo_median:
                selected = precise
        diagnostics = {
            **selected.diagnostics,
            "tta_candidates": reports,
            "selected_augmentation": selected_hypothesis.name,
            "turbo_median_confidence": turbo_median,
            "precise_median_confidence": precise_median,
            "selected_median_confidence": MedianConfidenceSelector.score(selected),
            "selected_matcher": selected.method,
            "turbo_hypothesis_count": len(hypotheses),
        }
        return MatchResult(
            points_fixed=selected.points_fixed,
            points_moving=selected.points_moving,
            confidence=selected.confidence,
            method=f"roma_tta_{selected.method}",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _restore(result: MatchResult, hypothesis: AugmentedImagePair) -> MatchResult:
        fixed_inverse = np.linalg.inv(hypothesis.fixed_original_to_augmented)
        moving_inverse = np.linalg.inv(hypothesis.moving_original_to_augmented)
        fixed = cv2.perspectiveTransform(
            np.asarray(result.points_fixed, dtype=np.float32)[None], fixed_inverse
        )[0]
        moving = cv2.perspectiveTransform(
            np.asarray(result.points_moving, dtype=np.float32)[None], moving_inverse
        )[0]
        return MatchResult(
            points_fixed=np.ascontiguousarray(fixed),
            points_moving=np.ascontiguousarray(moving),
            confidence=np.ascontiguousarray(result.confidence, dtype=np.float32),
            method=result.method,
            runtime_ms=result.runtime_ms,
            diagnostics={**result.diagnostics, "augmentation": hypothesis.name},
        )
