from __future__ import annotations

import cv2
import numpy as np

from fido_pipeline.data import FidoCase, VolumeGeometry
from fido_pipeline.enface import ProjectionGenerator, ProjectionSpec
from fido_pipeline.matching import (
    ConfidenceThresholdCorrespondenceFilter,
    MatchResult,
    MatcherCorrespondenceProvider,
    PassThroughCorrespondenceFilter,
)
from fido_pipeline.registration import AllCorrespondenceHomographyEstimator, OpenCVHomographyEstimator
from fido_pipeline.pipeline import BinaryMaskRegistrationPipeline
from fido_pipeline.visualization import ReprojectionThresholdVisualizer


class FakeMatcher:
    def match(self, fixed, moving):
        return MatchResult(
            points_fixed=np.array([[1, 2], [3, 4], [5, 6], [7, 8]], np.float32),
            points_moving=np.array([[0, 1], [2, 3], [4, 5], [6, 7]], np.float32),
            confidence=np.ones(4, np.float32), method="fake", runtime_ms=0,
        )


def test_provider_and_pass_through_filter_preserve_result():
    provider = MatcherCorrespondenceProvider(FakeMatcher())
    result = provider.provide(np.zeros((2, 2)), np.zeros((2, 2)))
    assert PassThroughCorrespondenceFilter().filter(result) is result
    np.testing.assert_array_equal(result.points_fixed[0], [1, 2])


def test_confidence_filter_retains_threshold_and_higher():
    matches = MatchResult(
        points_fixed=np.arange(8, dtype=np.float32).reshape(4, 2),
        points_moving=np.arange(8, dtype=np.float32).reshape(4, 2),
        confidence=np.array([0.1, 0.5, 0.75, 0.49], np.float32),
        method="fake", runtime_ms=3,
    )
    filtered = ConfidenceThresholdCorrespondenceFilter(0.5).filter(matches)
    np.testing.assert_allclose(filtered.confidence, [0.5, 0.75])
    assert filtered.diagnostics["retained_count"] == 2
    assert filtered.diagnostics["rejected_count"] == 2


def test_homography_estimator_recovers_synthetic_transform():
    moving = np.array(
        [[0, 0], [100, 0], [100, 100], [0, 100], [35, 60], [80, 25]], np.float32
    )
    expected = np.array([[1.1, 0.08, 20], [-0.04, 0.9, 15], [0.0002, -0.0001, 1]], np.float64)
    fixed = cv2.perspectiveTransform(moving[None], expected)[0]
    matches = MatchResult(fixed, moving, np.ones(len(moving), np.float32), "synthetic", 0)
    result = OpenCVHomographyEstimator(reprojection_threshold=0.1).estimate(matches)
    assert result.success
    actual = cv2.perspectiveTransform(moving[None], result.homography)[0]
    np.testing.assert_allclose(actual, fixed, atol=1e-3)


def test_all_correspondence_estimator_uses_every_valid_match():
    moving = np.array(
        [[0, 0], [100, 0], [100, 100], [0, 100], [35, 60], [80, 25]], np.float32
    )
    expected = np.array([[1.1, 0.08, 20], [-0.04, 0.9, 15], [0.0002, -0.0001, 1]], np.float64)
    fixed = cv2.perspectiveTransform(moving[None], expected)[0]
    matches = MatchResult(fixed, moving, np.ones(len(moving), np.float32), "synthetic", 0)
    result = AllCorrespondenceHomographyEstimator().estimate(matches)
    assert result.success
    assert result.diagnostics["used_count"] == len(moving)
    assert result.diagnostics["rejected_count"] == 0
    actual = cv2.perspectiveTransform(moving[None], result.homography)[0]
    np.testing.assert_allclose(actual, fixed, atol=1e-3)


def test_reprojection_visualizer_reports_pixel_errors():
    moving = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    fixed = moving + np.array([3, 4], np.float32)
    matches = MatchResult(fixed, moving, np.ones(4, np.float32), "shift", 0)
    visualizer = ReprojectionThresholdVisualizer(
        np.zeros((20, 20)), np.zeros((20, 20)), matches, np.eye(3)
    )
    np.testing.assert_allclose(visualizer.errors(), 5.0)


def test_pipeline_projection_spec_and_generator_are_mutually_exclusive():
    class FakeSegmenter:
        def generate(self, image):
            raise AssertionError("not called")

    class FakeProvider:
        def provide(self, fixed, moving):
            raise AssertionError("not called")

    spec = ProjectionSpec("mean", "mean")
    try:
        BinaryMaskRegistrationPipeline(
            segmenter=FakeSegmenter(), correspondence_provider=FakeProvider(),
            projection_spec=spec, enface_generator=ProjectionGenerator(spec),
        )
    except ValueError as error:
        assert "either enface_generator or projection_spec" in str(error)
    else:
        raise AssertionError("expected mutually exclusive projection settings")


def test_homography_estimator_returns_safe_failure_for_too_few_points():
    points = np.zeros((3, 2), np.float32)
    matches = MatchResult(points, points, np.ones(3, np.float32), "few", 0)
    result = OpenCVHomographyEstimator().estimate(matches)
    assert not result.success
    np.testing.assert_array_equal(result.homography, np.eye(3))
