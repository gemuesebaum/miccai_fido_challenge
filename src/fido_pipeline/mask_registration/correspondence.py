"""TTA-aware correspondence providers."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from fido_pipeline.matching import MatchResult, Matcher

from .baseclass import CorrespondenceProvider, MaskRepresentationBuilder, TestTimeAugmentation
from .models import AugmentedImagePair, ImagePair, MaskPair


class MedianConfidenceSelector:
    @staticmethod
    def score(result: MatchResult) -> float:
        confidence = np.asarray(result.confidence, dtype=np.float64)
        finite = confidence[np.isfinite(confidence)]
        return float(np.median(finite)) if len(finite) else float("-inf")


class FundusToolTipCropper:
    """Crop only the fixed/CF image around the shared tool point nearest its centre."""

    TOOL_CLASSES = ("forceps", "endoilluminator", "cannula")

    def __init__(
        self, crop_shape: tuple[int, int] = (512, 512), *, threshold: float = 0.5,
        must_contain_classes: tuple[str, ...] = (), contain_margin_px: int = 24,
    ):
        if len(crop_shape) != 2 or min(crop_shape) <= 0 or not 0 <= threshold <= 1:
            raise ValueError("invalid fundus tool crop configuration")
        if contain_margin_px < 0:
            raise ValueError("contain_margin_px must be non-negative")
        self.crop_shape = tuple(map(int, crop_shape))
        self.threshold = float(threshold)
        # Classes (e.g. "ilm") whose bilateral fixed-mask extent the crop
        # below is grown -- never shrunk -- to fully contain, plus a margin.
        # The crop stays tip-centered by default; this only expands it.
        self.must_contain_classes = tuple(must_contain_classes)
        self.contain_margin_px = int(contain_margin_px)

    def crop(self, pair: MaskPair, images: ImagePair):
        active = set(pair.active_class_indices)
        explicit_tool = pair.metadata.get("tool_tip_class_name")
        if explicit_tool is not None:
            if explicit_tool not in self.TOOL_CLASSES or explicit_tool not in pair.class_names:
                raise ValueError(f"invalid explicit tool-tip class: {explicit_tool!r}")
            explicit_index = pair.class_names.index(explicit_tool)
            if explicit_index not in active:
                raise ValueError(
                    f"explicit tool-tip class {explicit_tool!r} is not active for matching"
                )
            tool_indices = (explicit_index,)
        else:
            tool_indices = tuple(
                index for index, name in enumerate(pair.class_names)
                if index in active and name in self.TOOL_CLASSES
            )
        fixed_height, fixed_width = images.fixed.shape[:2]
        identity = np.eye(3, dtype=np.float64)
        if not tool_indices:
            return images, identity, {
                "enabled": True, "applied": False,
                "reason": "no shared active operating-tool class",
                "candidate_tools": (),
            }
        # Adaptive registration may provide a cleaned tool tensor exclusively
        # for locating the entry/tip. The matcher image itself was already
        # rendered from ``pair.fixed`` and therefore retains every bilateral
        # class and the complete original mask evidence.
        tip_probabilities = pair.metadata.get("tool_tip_fixed_probabilities", pair.fixed)
        tip_probabilities = np.asarray(tip_probabilities, dtype=np.float32)
        if tip_probabilities.shape != pair.fixed.shape:
            raise ValueError("tool_tip_fixed_probabilities must match the fixed mask tensor")
        support = np.max(tip_probabilities[list(tool_indices)], axis=0) >= self.threshold
        y, x = np.nonzero(support)
        if not len(x):
            return images, identity, {
                "enabled": True, "applied": False,
                "reason": "shared tool classes have no fixed-image pixels above threshold",
                "candidate_tools": tuple(pair.class_names[index] for index in tool_indices),
            }
        points = np.column_stack((x, y))
        tip, entry, axis, maximum_distance = self._tip_from_boundary_distance(
            points, fixed_width, fixed_height,
        )
        crop_height = min(self.crop_shape[0], fixed_height)
        crop_width = min(self.crop_shape[1], fixed_width)
        x0 = int(np.clip(round(float(tip[0]) - crop_width / 2), 0, fixed_width - crop_width))
        y0 = int(np.clip(round(float(tip[1]) - crop_height / 2), 0, fixed_height - crop_height))
        x1, y1 = x0 + crop_width, y0 + crop_height
        contained_classes = ()
        if self.must_contain_classes:
            x0, y0, x1, y1, contained_classes = self._expand_to_contain(
                pair, (x0, y0, x1, y1), fixed_width, fixed_height,
            )
            crop_height, crop_width = y1 - y0, x1 - x0
        cropped = np.ascontiguousarray(images.fixed[y0:y1, x0:x1])
        crop_to_full = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float64)
        probabilities = tip_probabilities[list(tool_indices), int(tip[1]), int(tip[0])]
        identified = pair.class_names[tool_indices[int(np.argmax(probabilities))]]
        if explicit_tool is not None and identified != explicit_tool:
            raise RuntimeError(
                f"tip-class invariant violated: requested {explicit_tool}, identified {identified}"
            )
        if not support[int(entry[1]), int(entry[0])] or not support[int(tip[1]), int(tip[0])]:
            raise RuntimeError("entry/tip must lie on the explicit cleaned tool mask")
        return ImagePair(cropped, images.moving), crop_to_full, {
            "enabled": True, "applied": True,
            "reason": "cropped CF around tool pixel farthest from its boundary-entry pixel",
            "identified_tool": identified,
            "explicit_tool_class": explicit_tool,
            "candidate_tools": tuple(pair.class_names[index] for index in tool_indices),
            "tip_xy_full": tuple(map(int, tip)),
            "entry_xy_full": tuple(float(value) for value in entry),
            "tool_axis_xy": tuple(float(value) for value in axis),
            "entry_to_tip_distance_px": maximum_distance,
            "tip_method": "all_tool_pixels_farthest_from_boundary_entry",
            "tip_mask_source": (
                "precleaned_tool_only" if "tool_tip_fixed_probabilities" in pair.metadata
                else "registration_mask"
            ),
            "matcher_crop_source": "full_active_bilateral_representation",
            "connectivity_used": False,
            "crop_xyxy_full": (x0, y0, x1, y1),
            "requested_crop_shape": self.crop_shape,
            "actual_crop_shape": (crop_height, crop_width),
            "must_contain_classes": self.must_contain_classes,
            "contained_classes": contained_classes,
            "oct_cropped": False,
        }

    def _expand_to_contain(self, pair, box, width, height):
        """Grow (never shrink) ``box`` to fully contain each present class in
        ``self.must_contain_classes``, plus ``self.contain_margin_px``,
        clipped to the image bounds."""
        x0, y0, x1, y1 = box
        contained = []
        for name in self.must_contain_classes:
            if name not in pair.class_names:
                continue
            index = pair.class_names.index(name)
            mask = pair.fixed[index] >= self.threshold
            if not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            margin = self.contain_margin_px
            x0 = min(x0, int(xs.min()) - margin)
            y0 = min(y0, int(ys.min()) - margin)
            x1 = max(x1, int(xs.max()) + 1 + margin)
            y1 = max(y1, int(ys.max()) + 1 + margin)
            contained.append(name)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        return x0, y0, x1, y1, tuple(contained)

    @staticmethod
    def _tip_from_boundary_distance(points, width, height):
        points = np.asarray(points, dtype=np.float64)
        boundary_distance = np.minimum.reduce((
            points[:, 0], points[:, 1],
            width - 1 - points[:, 0], height - 1 - points[:, 1],
        ))
        entry_candidates = points[boundary_distance == boundary_distance.min()]
        # Several handle pixels commonly have the same minimum edge distance.
        # Select the one nearest the cleaned mask centre of mass rather than a
        # remote corner/noisy extremum, then define the tip as the farthest
        # actual foreground pixel from that entry point.
        centre = points.mean(axis=0)
        best_entry = entry_candidates[
            int(np.argmin(np.sum((entry_candidates - centre) ** 2, axis=1)))
        ]
        squared = np.sum((points - best_entry) ** 2, axis=1)
        best_squared_distance = float(squared.max())
        best_tip = points[int(np.argmax(squared))]
        vector = best_tip - best_entry
        distance = float(np.sqrt(best_squared_distance))
        axis = vector / distance if distance > 0 else np.zeros(2, dtype=np.float64)
        return best_tip.astype(np.int64), best_entry, axis, distance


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
        fixed_cropper: FundusToolTipCropper | None = None,
    ) -> None:
        self.representation = representation
        self.augmentation = augmentation
        self.turbo_matcher = turbo_matcher
        self.precise_matcher = precise_matcher
        self.use_precise_only_if_median_improves = bool(use_precise_only_if_median_improves)
        self.fixed_cropper = fixed_cropper

    def provide(self, pair: MaskPair) -> MatchResult:
        started = perf_counter()
        images = self.representation.build(pair)
        fixed_crop_to_full = np.eye(3, dtype=np.float64)
        crop_report = {"enabled": False, "applied": False, "reason": "disabled"}
        if self.fixed_cropper is not None:
            images, fixed_crop_to_full, crop_report = self.fixed_cropper.crop(pair, images)
        hypotheses = tuple(self.augmentation.generate(images))
        if not hypotheses:
            raise ValueError("test-time augmentation produced no hypotheses")
        turbo_results = []
        reports = []
        for hypothesis in hypotheses:
            augmented = self.turbo_matcher.match(
                hypothesis.images.fixed, hypothesis.images.moving
            )
            restored = self._restore(augmented, hypothesis, fixed_crop_to_full)
            median = MedianConfidenceSelector.score(restored)
            turbo_results.append((median, hypothesis, restored))
            reports.append({
                "name": hypothesis.name,
                "median_confidence": median,
                "mean_confidence": float(np.mean(restored.confidence)),
                "p90_confidence": float(np.quantile(restored.confidence, 0.9)),
                "correspondence_count": len(restored.confidence),
                "count_above_080": int(np.count_nonzero(restored.confidence >= 0.80)),
                "count_above_090": int(np.count_nonzero(restored.confidence >= 0.90)),
                "runtime_ms": restored.runtime_ms,
            })
        turbo_median, selected_hypothesis, turbo = max(turbo_results, key=lambda item: item[0])
        selected = turbo
        precise_median = None
        if self.precise_matcher is not None:
            precise_augmented = self.precise_matcher.match(
                selected_hypothesis.images.fixed, selected_hypothesis.images.moving
            )
            precise = self._restore(precise_augmented, selected_hypothesis, fixed_crop_to_full)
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
            "fundus_tool_tip_crop": crop_report,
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
    def _restore(
        result: MatchResult, hypothesis: AugmentedImagePair,
        fixed_crop_to_full: np.ndarray | None = None,
    ) -> MatchResult:
        fixed_inverse = np.linalg.inv(hypothesis.fixed_original_to_augmented)
        moving_inverse = np.linalg.inv(hypothesis.moving_original_to_augmented)
        fixed = cv2.perspectiveTransform(
            np.asarray(result.points_fixed, dtype=np.float32)[None], fixed_inverse
        )[0]
        if fixed_crop_to_full is not None:
            fixed = cv2.perspectiveTransform(
                fixed[None], np.asarray(fixed_crop_to_full, dtype=np.float64)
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
