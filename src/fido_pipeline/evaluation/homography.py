"""Ground-truth-only homography evaluation, disjoint from registration."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class HomographyEvaluationResult:
    predicted_points: NDArray[np.float64]
    reference_points: NDArray[np.float64]
    point_errors: NDArray[np.float64]
    mean_corner_error_px: float
    pass_thresholds: dict[int, bool]
    fido_auc: float


class FidoHomographyEvaluator:
    """Evaluate a prediction against either a GT homography or GT points."""

    def __init__(self, *, maximum_auc_threshold_px: int = 20, pass_thresholds=(10, 20)) -> None:
        self.maximum_auc_threshold_px = int(maximum_auc_threshold_px)
        self.pass_thresholds = tuple(map(int, pass_thresholds))

    def evaluate(
        self,
        predicted_homography,
        *,
        reference_homography=None,
        reference_points=None,
        source_points=None,
    ) -> HomographyEvaluationResult:
        if (reference_homography is None) == (reference_points is None):
            raise ValueError("provide exactly one of reference_homography or reference_points")
        source = np.asarray(
            [[0, 0], [1, 0], [1, 1], [0, 1]] if source_points is None else source_points,
            dtype=np.float64,
        )
        if source.shape != (4, 2):
            raise ValueError("source_points must have shape (4,2)")
        predicted = self._project(predicted_homography, source)
        reference = (
            self._project(reference_homography, source)
            if reference_homography is not None
            else np.asarray(reference_points, dtype=np.float64)
        )
        if reference.shape != (4, 2):
            raise ValueError("reference_points must have shape (4,2)")
        errors = np.linalg.norm(predicted - reference, axis=1)
        mean = float(errors.mean())
        passes = {threshold: mean <= threshold for threshold in self.pass_thresholds}
        auc = float(np.mean([mean <= threshold for threshold in range(self.maximum_auc_threshold_px + 1)]))
        return HomographyEvaluationResult(
            predicted_points=predicted,
            reference_points=reference,
            point_errors=errors,
            mean_corner_error_px=mean,
            pass_thresholds=passes,
            fido_auc=auc,
        )

    @staticmethod
    def _project(homography, points):
        matrix = np.asarray(homography, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        return cv2.perspectiveTransform(points.astype(np.float64)[None], matrix)[0]
