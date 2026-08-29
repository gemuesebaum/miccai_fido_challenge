import cv2
import numpy as np

from fido_pipeline.matching import MatchResult, Matcher, RotationSearchMatcher


class SequentialConfidenceMatcher(Matcher):
    def __init__(self) -> None:
        self.confidences = (0.2, 0.95, 0.4)
        self.calls = 0

    def match(self, fixed, moving) -> MatchResult:
        confidence = self.confidences[self.calls]
        self.calls += 1
        return MatchResult(
            points_fixed=np.array([[20, 20]], dtype=np.float32),
            points_moving=np.array([[10, 5]], dtype=np.float32),
            confidence=np.array([confidence], dtype=np.float32),
            method="fake", runtime_ms=1.0,
        )


def test_rotation_search_selects_confident_candidate_and_restores_coordinates() -> None:
    base = SequentialConfidenceMatcher()
    matcher = RotationSearchMatcher(
        base, angles_degrees=(0, 90, 180), confidence_threshold=0.9
    )
    image = np.zeros((32, 32), dtype=np.uint8)

    result = matcher.match(image, image)

    assert base.calls == 3
    assert result.diagnostics["selected_rotation_degrees"] == 90
    assert [row["high_confidence_count"] for row in result.diagnostics["rotation_candidates"]] == [0, 1, 0]
    rotation = cv2.getRotationMatrix2D((15.5, 15.5), 90, 1.0)
    expected = cv2.transform(
        np.array([[[10, 5]]], dtype=np.float32), cv2.invertAffineTransform(rotation)
    )[0, 0]
    np.testing.assert_allclose(result.points_moving[0], expected)
