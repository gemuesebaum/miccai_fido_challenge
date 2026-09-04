"""Robust projective transform estimation from sparse correspondences."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from fido_pipeline.matching.baseclass import MatchResult

from .baseclass import RegistrationResult, TransformEstimator


class AllCorrespondenceHomographyEstimator(TransformEstimator):
    """Fit a moving-to-fixed homography using every valid correspondence.

    This performs OpenCV's regular non-robust homography fit. It deliberately
    has no RANSAC threshold and no inlier rejection; the preceding pipeline
    filter is solely responsible for deciding which matches are included.
    """

    def estimate(self, matches: MatchResult) -> RegistrationResult:
        started = perf_counter()
        moving = np.asarray(matches.points_moving, dtype=np.float64)
        fixed = np.asarray(matches.points_fixed, dtype=np.float64)
        valid = np.isfinite(moving).all(axis=1) & np.isfinite(fixed).all(axis=1)
        moving, fixed = moving[valid], fixed[valid]
        if len(moving) < 4:
            return _failure_result(
                started, len(moving), "fewer than four valid correspondences",
                "opencv_all_correspondences",
            )

        homography, _ = cv2.findHomography(moving, fixed, method=0)
        if homography is None or not np.isfinite(homography).all():
            return _failure_result(
                started, len(moving), "least-squares estimation failed",
                "opencv_all_correspondences",
            )
        homography = _normalize_homography(homography)
        projected = cv2.perspectiveTransform(moving[None].astype(np.float32), homography)[0]
        errors = np.linalg.norm(projected - fixed, axis=1)
        return RegistrationResult(
            homography=homography,
            method="opencv_all_correspondences",
            runtime_ms=(perf_counter() - started) * 1000,
            success=True,
            diagnostics={
                "valid_count": len(moving),
                "used_count": len(moving),
                "rejected_count": 0,
                "mean_reprojection_error": float(errors.mean()),
                "median_reprojection_error": float(np.median(errors)),
                "max_reprojection_error": float(errors.max()),
            },
        )


class OpenCVHomographyEstimator(TransformEstimator):
    """Estimate a moving-to-fixed homography with USAC/MAGSAC."""

    def __init__(
        self,
        *,
        reprojection_threshold: float = 20.0,
        confidence: float = 0.999,
        max_iterations: int = 10_000,
    ) -> None:
        self.reprojection_threshold = float(reprojection_threshold)
        self.confidence = float(confidence)
        self.max_iterations = int(max_iterations)

    def estimate(self, matches: MatchResult) -> RegistrationResult:
        started = perf_counter()
        moving = np.asarray(matches.points_moving, dtype=np.float64)
        fixed = np.asarray(matches.points_fixed, dtype=np.float64)
        valid = np.isfinite(moving).all(axis=1) & np.isfinite(fixed).all(axis=1)
        moving, fixed = moving[valid], fixed[valid]
        if len(moving) < 4:
            return _failure_result(
                started, len(moving), "fewer than four valid correspondences",
                "opencv_usac_magsac",
            )

        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        homography, inliers = cv2.findHomography(
            moving,
            fixed,
            method=method,
            ransacReprojThreshold=self.reprojection_threshold,
            maxIters=self.max_iterations,
            confidence=self.confidence,
        )
        if homography is None or not np.isfinite(homography).all():
            return _failure_result(
                started, len(moving), "robust estimation failed", "opencv_usac_magsac"
            )
        homography = _normalize_homography(homography)
        mask = np.ones(len(moving), dtype=bool) if inliers is None else inliers.reshape(-1).astype(bool)
        projected = cv2.perspectiveTransform(moving[None].astype(np.float32), homography)[0]
        errors = np.linalg.norm(projected - fixed, axis=1)
        return RegistrationResult(
            homography=homography,
            method="opencv_usac_magsac" if method != cv2.RANSAC else "opencv_ransac",
            runtime_ms=(perf_counter() - started) * 1000,
            success=True,
            diagnostics={
                "valid_count": len(moving),
                "inlier_count": int(mask.sum()),
                "inlier_fraction": float(mask.mean()),
                "inlier_mask": mask,
                "mean_inlier_reprojection_error": float(errors[mask].mean()) if mask.any() else None,
                "reprojection_threshold": self.reprojection_threshold,
            },
        )

class SimilarityHomographyEstimator(TransformEstimator):
    """Estimate a moving-to-fixed SIMILARITY transform (rotation + uniform
    scale + translation, 4 DOF) with RANSAC, embedded as a homography.

    Use this instead of ``OpenCVHomographyEstimator`` when every
    correspondence is spatially clustered in one small region (e.g. a
    single-instrument tip crop) with no other shared structure in the
    scene. Such a cluster can reliably constrain 4 DOF but not a full
    8-DOF projective homography: a full-homography fit there typically
    looks correct locally but extrapolates arbitrarily -- and badly --
    everywhere else in the frame, because nothing in the data constrains
    the perspective terms. ``cv2.estimateAffinePartial2D`` performs the
    same RANSAC-based robust fit as MAGSAC/USAC above, just restricted to
    this smaller, well-conditioned model, fit directly rather than fit
    broad then walked back down -- so the result is exactly square
    (``h31 = h32 = 0``, ``h33 = 1``: a similarity transform is a genuine
    special case of a homography, not an approximation of one).
    """

    def __init__(
        self,
        *,
        reprojection_threshold: float = 20.0,
        confidence: float = 0.999,
        max_iterations: int = 10_000,
    ) -> None:
        self.reprojection_threshold = float(reprojection_threshold)
        self.confidence = float(confidence)
        self.max_iterations = int(max_iterations)

    def estimate(self, matches: MatchResult) -> RegistrationResult:
        started = perf_counter()
        moving = np.asarray(matches.points_moving, dtype=np.float64)
        fixed = np.asarray(matches.points_fixed, dtype=np.float64)
        valid = np.isfinite(moving).all(axis=1) & np.isfinite(fixed).all(axis=1)
        moving, fixed = moving[valid], fixed[valid]
        if len(moving) < 4:
            return _failure_result(
                started, len(moving), "fewer than four valid correspondences",
                "opencv_similarity_ransac",
            )

        affine, inliers = cv2.estimateAffinePartial2D(
            moving, fixed, method=cv2.RANSAC,
            ransacReprojThreshold=self.reprojection_threshold,
            maxIters=self.max_iterations, confidence=self.confidence,
        )
        if affine is None or not np.isfinite(affine).all():
            return _failure_result(
                started, len(moving), "robust similarity estimation failed",
                "opencv_similarity_ransac",
            )
        homography = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float64)
        mask = np.ones(len(moving), dtype=bool) if inliers is None else inliers.reshape(-1).astype(bool)
        projected = cv2.perspectiveTransform(
            moving[None].astype(np.float32), homography.astype(np.float32),
        )[0]
        errors = np.linalg.norm(projected - fixed, axis=1)
        return RegistrationResult(
            homography=homography,
            method="opencv_similarity_ransac",
            runtime_ms=(perf_counter() - started) * 1000,
            success=True,
            diagnostics={
                "valid_count": len(moving),
                "inlier_count": int(mask.sum()),
                "inlier_fraction": float(mask.mean()),
                "inlier_mask": mask,
                "mean_inlier_reprojection_error": float(errors[mask].mean()) if mask.any() else None,
                "reprojection_threshold": self.reprojection_threshold,
                "scale": float(np.hypot(homography[0, 0], homography[1, 0])),
                "rotation_degrees": float(np.degrees(np.arctan2(homography[1, 0], homography[0, 0]))),
            },
        )


def _normalize_homography(homography: np.ndarray) -> np.ndarray:
    result = np.asarray(homography, dtype=np.float64)
    if abs(result[2, 2]) > 1e-12:
        result /= result[2, 2]
    return result


def _failure_result(
    started: float, count: int, reason: str, method: str
) -> RegistrationResult:
    return RegistrationResult(
        homography=np.eye(3, dtype=np.float64),
        method=method,
        runtime_ms=(perf_counter() - started) * 1000,
        success=False,
        diagnostics={"valid_count": count, "failure_reason": reason},
    )
