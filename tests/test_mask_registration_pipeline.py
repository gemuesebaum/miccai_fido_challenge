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
    GeometricTestTimeAugmentation,
    MaskPair,
    MaskRegistrationPipeline,
    MaskRegistrationRecipe,
    NeverFallback,
    NoAugmentation,
    NoRefinement,
    PassThroughMaskPairProcessor,
    RoMaTestTimeAugmentationProvider,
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


def test_top_fraction_retains_highest_confidences() -> None:
    result = FixedCorrespondenceProvider().provide(mask_pair())
    filtered = TopFractionCorrespondenceFilter(.4, minimum_count=4).filter(result)
    assert len(filtered.confidence) == 4
    assert filtered.confidence.min() >= .6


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
