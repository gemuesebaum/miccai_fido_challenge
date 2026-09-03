import json

import cv2
import numpy as np
import pytest

from fido_pipeline.benchmarking import (
    BenchmarkCase, JsonlBenchmarkRecorder, RecipeBenchmarkRunner,
)
from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.mask_registration import (
    BilateralClassPresenceProcessor,
    BinaryUnionRepresentation,
    FinalDiceCandidateSelector,
    FundusToolTipCropper,
    GeometricTestTimeAugmentation,
    ImagePair,
    MaskPair,
    MaskRegistrationPipeline,
    MaskRegistrationRecipe,
    NeverFallback,
    NoAugmentation,
    NoRefinement,
    PassThroughMaskPairProcessor,
    RoMaTestTimeAugmentationProvider,
    SemanticEndpointEvidenceFilter,
    TopFractionCorrespondenceFilter,
)
from fido_pipeline.mask_registration.baseclass import CorrespondenceProvider
from fido_pipeline.matching import MatchResult, Matcher
from fido_pipeline.registration import OpenCVHomographyEstimator


class FixedCorrespondenceProvider(CorrespondenceProvider):
    def provide(self, pair):
        moving = np.array([[0, 0], [16, 0], [16, 16], [0, 16], [8, 8]], np.float32)
        fixed = moving * 2
        return MatchResult(fixed, moving, np.linspace(.5, .9, 5, dtype=np.float32), "fixed", 0)


class SequentialMatcher(Matcher):
    def __init__(self, medians):
        self.medians = iter(medians)

    def match(self, fixed, moving):
        confidence = float(next(self.medians))
        return MatchResult(
            np.array([[5, 5], [10, 5], [10, 10], [5, 10]], np.float32),
            np.array([[4, 4], [8, 4], [8, 8], [4, 8]], np.float32),
            np.full(4, confidence, np.float32), "sequential", 1,
            diagnostics={"moving_shape": moving.shape[:2]},
        )


def mask_pair():
    fixed = np.zeros((2, 32, 32), np.float32)
    moving = np.zeros((2, 16, 16), np.float32)
    fixed[0, 4:12, 4:12] = 1
    moving[0, 2:6, 2:6] = 1
    fixed[1, 20:25, 20:25] = 1
    return MaskPair(fixed, moving, ("vessels", "tool"), case_id="case")


def test_bilateral_processor_zeros_unmatched_class() -> None:
    result = BilateralClassPresenceProcessor(
        threshold=.5, minimum_foreground_pixels=2
    ).process(mask_pair())
    assert result.active_class_indices == (0,)
    assert not result.fixed[1].any()
    assert not result.moving[1].any()


def test_tta_provider_selects_median_and_maps_points_back() -> None:
    pair = PassThroughMaskPairProcessor().process(mask_pair())
    provider = RoMaTestTimeAugmentationProvider(
        representation=BinaryUnionRepresentation(moving_shape=(16, 16)),
        augmentation=GeometricTestTimeAugmentation(rotations_degrees=(0, 90)),
        turbo_matcher=SequentialMatcher((.2, .8)),
        precise_matcher=SequentialMatcher((.9,)),
    )
    result = provider.provide(pair)
    assert result.diagnostics["selected_augmentation"] == "rotation_90"
    assert result.diagnostics["selected_median_confidence"] == pytest.approx(.9)
    rotation = cv2.getRotationMatrix2D((7.5, 7.5), 90, 1)
    expected = cv2.transform(
        np.array([[[4, 4]]], np.float32), cv2.invertAffineTransform(rotation)
    )[0, 0]
    np.testing.assert_allclose(result.points_moving[0], expected)


def test_fundus_tool_crop_restores_matches_to_full_coordinates() -> None:
    fixed = np.zeros((1, 1024, 1024), np.float32)
    moving = np.zeros((1, 512, 512), np.float32)
    fixed[0, 400:430, 700:850] = 1
    fixed[0, 414, 300] = 1  # disconnected predicted tip fragment
    moving[0, 200:250, 300:350] = 1
    pair = MaskPair(
        fixed, moving, ("forceps",),
        metadata={"active_class_indices": (0,)},
    )

    class RecordingMatcher(Matcher):
        def __init__(self): self.fixed_shape = None
        def match(self, fixed_image, moving_image):
            self.fixed_shape = fixed_image.shape[:2]
            points = np.array([[10, 20], [20, 20], [20, 30], [10, 30]], np.float32)
            return MatchResult(points, points, np.ones(4, np.float32), "recording", 0)

    matcher = RecordingMatcher()
    provider = RoMaTestTimeAugmentationProvider(
        representation=BinaryUnionRepresentation(moving_shape=(512, 512)),
        augmentation=NoAugmentation(), turbo_matcher=matcher,
        fixed_cropper=FundusToolTipCropper((512, 512)),
    )
    result = provider.provide(pair)
    report = result.diagnostics["fundus_tool_tip_crop"]
    assert matcher.fixed_shape == (512, 512)
    assert report["applied"] and report["oct_cropped"] is False
    assert report["tip_method"] == "all_tool_pixels_farthest_from_boundary_entry"
    assert report["connectivity_used"] is False
    # This synthetic component lies nearer the right image edge, so the
    # boundary-entry side is its right end and the inferred tip is its left end.
    assert report["entry_xy_full"][0] > report["tip_xy_full"][0]
    assert report["tip_xy_full"] == (300, 414)
    x0, y0, _, _ = report["crop_xyxy_full"]
    np.testing.assert_allclose(result.points_fixed[0], [10 + x0, 20 + y0])
    np.testing.assert_allclose(result.points_moving[0], [10, 20])


def test_tool_tip_crop_expands_to_contain_required_class() -> None:
    height, width = 1024, 1024
    fixed = np.zeros((2, height, width), np.float32)
    # A small cannula blob near the top-left, far from a large ILM region
    # near the bottom-right -- a plain tip-centered 128x128 crop would not
    # reach the ILM at all.
    fixed[0, 50:70, 50:70] = 1
    fixed[1, 700:780, 700:900] = 1
    pair = MaskPair(
        fixed, fixed, ("cannula", "ilm"),
        metadata={"active_class_indices": (0, 1)},
    )
    images = ImagePair(np.zeros((height, width, 3), np.uint8), np.zeros((1, 1, 3), np.uint8))

    baseline = FundusToolTipCropper((128, 128), threshold=0.5)
    _, _, baseline_report = baseline.crop(pair, images)
    x0, y0, x1, y1 = baseline_report["crop_xyxy_full"]
    assert not (x0 <= 700 and y0 <= 700 and x1 >= 900 and y1 >= 780), (
        "test setup invariant: the baseline crop must NOT already contain the ILM region"
    )

    expanding = FundusToolTipCropper(
        (128, 128), threshold=0.5, must_contain_classes=("ilm",), contain_margin_px=10,
    )
    _, _, report = expanding.crop(pair, images)
    ex0, ey0, ex1, ey1 = report["crop_xyxy_full"]
    assert report["contained_classes"] == ("ilm",)
    assert report["must_contain_classes"] == ("ilm",)
    # Grown to fully contain the ILM bounding box (700:780, 700:900) + margin.
    assert ex0 <= 700 - 10 and ey0 <= 700 - 10
    assert ex1 >= 900 + 10 and ey1 >= 780 + 10
    # Never shrinks below the original tip-centered box.
    assert ex0 <= x0 and ey0 <= y0 and ex1 >= x1 and ey1 >= y1
    # Stays within image bounds.
    assert 0 <= ex0 and 0 <= ey0 and ex1 <= width and ey1 <= height


def test_top_fraction_retains_highest_confidences() -> None:
    result = FixedCorrespondenceProvider().provide(mask_pair())
    filtered = TopFractionCorrespondenceFilter(.4, minimum_count=4).filter(result)
    assert len(filtered.confidence) == 4
    assert filtered.confidence.min() >= .6


def test_semantic_endpoint_filter_uses_radius_and_same_class() -> None:
    pair = mask_pair()
    matches = MatchResult(
        points_fixed=np.array([[5, 5], [12, 5], [5, 12], [12, 12], [30, 30]], np.float32),
        points_moving=np.array([[3, 3], [7, 3], [3, 7], [7, 7], [15, 15]], np.float32),
        confidence=np.ones(5, np.float32), method="fixed", runtime_ms=0,
        diagnostics={"moving_shape": (16, 16)},
    )
    strict = SemanticEndpointEvidenceFilter(radius_px=0, minimum_count=4)
    with pytest.raises(ValueError, match="retained only"):
        strict.filter_for_pair(matches, pair)
    tolerant = SemanticEndpointEvidenceFilter(radius_px=8, minimum_count=4)
    result = tolerant.filter_for_pair(matches, pair)
    report = result.diagnostics["endpoint_evidence_filter"]
    assert report["radius_px"] == 8
    assert report["retained_count"] >= 4


def test_bilateral_processor_reports_tool_only_path() -> None:
    pair = mask_pair()
    fixed, moving = pair.fixed.copy(), pair.moving.copy()
    fixed[0] = 0
    moving[0] = 0
    moving[1, 10:15, 10:15] = 1
    tool_pair = MaskPair(fixed, moving, ("vessels", "forceps"))
    result = BilateralClassPresenceProcessor(
        threshold=.5, minimum_foreground_pixels=2,
    ).process(tool_pair)
    assert result.metadata["evidence_path"] == "tools_only"
    assert result.metadata["identified_shared_tools"] == ("forceps",)


def test_recipe_pipeline_and_separate_benchmark_record(tmp_path) -> None:
    recipe = MaskRegistrationRecipe(
        name="test",
        mask_processor=PassThroughMaskPairProcessor(),
        correspondence_provider=FixedCorrespondenceProvider(),
        correspondence_filters=(TopFractionCorrespondenceFilter(1.0),),
        homography_estimator=OpenCVHomographyEstimator(reprojection_threshold=1),
        refiner=NoRefinement(),
        fallback_policy=NeverFallback(),
        candidate_selector=FinalDiceCandidateSelector(),
    )
    pipeline = MaskRegistrationPipeline(recipe)
    pair = mask_pair()
    result = pipeline.register(pair)
    assert result.success
    np.testing.assert_allclose(result.homography, np.diag([2, 2, 1]), atol=1e-5)

    benchmark_case = BenchmarkCase(
        "case", pair,
        source_points=np.array([[0, 0], [16, 0], [16, 16], [0, 16]], float),
        reference_homography=np.diag([2, 2, 1]),
    )
    with JsonlBenchmarkRecorder(tmp_path) as recorder:
        RecipeBenchmarkRunner(
            {"test": pipeline}, evaluator=FidoHomographyEvaluator(), recorder=recorder
        ).run([benchmark_case])
    record = json.loads((tmp_path / "cases.jsonl").read_text())
    assert "recipe_specification" not in record
    assert record["final_evaluation"]["mean_corner_error_px"] < 1e-5
    assert record["final_evaluation"]["pass_thresholds"]["10"] is True
