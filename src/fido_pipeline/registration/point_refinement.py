"""Differentiable homography refinement directly against RoMa correspondences."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .baseclass import RegistrationResult
from .class_dice import _homography_from_four_points, _squareness_penalty, _transform_points


class CorrespondencePointHomographyRefiner:
    """Refine a homography against the same correspondences that fit it.

    Unlike ``ClassAwareDiceHomographyRefiner`` (mask-overlap fitness), the
    objective here is the confidence-weighted mean point-to-point
    reprojection distance of the correspondences MAGSAC already selected as
    inliers for the initial fit -- a much stronger, lower-noise signal than
    Dice mask overlap when the active region is small/sparse (e.g. a single
    instrument crop). Optimized jointly with an optional squareness prior,
    on the same 4-corner-offset parametrization used by
    ``ClassAwareDiceHomographyRefiner`` (so the two remain directly
    comparable and share the same squareness penalty).

    This does not implement ``TransformRefiner``/``MaskHomographyRefiner``
    (it needs correspondences, not mask arrays) -- callers dispatch to it
    explicitly, e.g. ``RuleBasedMaskRegistrationPipeline`` for its tool-only
    follow-up refinement.
    """

    def __init__(
        self,
        *,
        iterations: int = 150,
        learning_rate: float = 1.0,
        canvas_shape: tuple[int, int] = (512, 512),
        device: str | None = None,
        regularization: float = 1e-4,
        early_stopping_patience: int | None = 30,
        minimum_delta: float = 1e-5,
        squareness_weight: float = 0.0,
        inliers_only: bool = True,
        minimum_correspondences: int = 4,
    ) -> None:
        if iterations <= 0 or learning_rate <= 0:
            raise ValueError("iterations and learning_rate must be positive")
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.canvas_shape = tuple(map(int, canvas_shape))
        self.device_name = device
        self.regularization = float(regularization)
        self.early_stopping_patience = early_stopping_patience
        self.minimum_delta = float(minimum_delta)
        self.squareness_weight = float(squareness_weight)
        self.inliers_only = bool(inliers_only)
        self.minimum_correspondences = int(minimum_correspondences)

    def refine(self, initial: RegistrationResult, correspondences) -> RegistrationResult:
        """``correspondences`` is a MatchResult (points_fixed/points_moving/confidence)."""
        import torch

        started = perf_counter()
        points_fixed = np.asarray(correspondences.points_fixed, dtype=np.float64)
        points_moving = np.asarray(correspondences.points_moving, dtype=np.float64)
        confidence = np.asarray(correspondences.confidence, dtype=np.float64)
        inlier_mask = initial.diagnostics.get("inlier_mask") if self.inliers_only else None
        if inlier_mask is not None:
            inlier_mask = np.asarray(inlier_mask, dtype=bool)
            points_fixed, points_moving, confidence = (
                points_fixed[inlier_mask], points_moving[inlier_mask], confidence[inlier_mask],
            )
        if len(points_fixed) < self.minimum_correspondences:
            # Too few correspondences (post inlier-filtering) to refine
            # meaningfully -- the initial fit is the best available answer.
            return initial

        device = torch.device(self.device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        points_fixed_t = torch.as_tensor(points_fixed, dtype=torch.float32, device=device)
        points_moving_t = torch.as_tensor(points_moving, dtype=torch.float32, device=device)
        weight_t = torch.as_tensor(confidence, dtype=torch.float32, device=device)
        weight_t = weight_t / weight_t.sum().clamp_min(1e-8)

        height, width = self.canvas_shape
        source_corners = torch.tensor(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=torch.float32, device=device,
        )
        initial_matrix = torch.as_tensor(initial.homography, dtype=torch.float32, device=device)
        target_corners = _transform_points(initial_matrix, source_corners).detach()
        corner_offsets = torch.nn.Parameter(torch.zeros((4, 2), device=device))
        optimizer = torch.optim.Adam([corner_offsets], lr=self.learning_rate)

        def mean_distance(matrix):
            warped = _transform_points(matrix, points_moving_t)
            distance = (warped - points_fixed_t).norm(dim=1)
            return (weight_t * distance).sum()

        history: list[float] = []
        best_offsets = corner_offsets.detach().clone()
        with torch.no_grad():
            distance_before = float(mean_distance(initial_matrix))
        best_loss = distance_before
        stale = 0

        for _ in range(self.iterations):
            optimizer.zero_grad(set_to_none=True)
            points = target_corners + corner_offsets
            matrix = _homography_from_four_points(source_corners, points)
            loss = mean_distance(matrix)
            loss = loss + self.regularization * corner_offsets.square().mean()
            if self.squareness_weight:
                loss = loss + self.squareness_weight * _squareness_penalty(points)
            loss.backward()
            optimizer.step()
            value = float(loss.detach())
            history.append(value)
            if value < best_loss - self.minimum_delta:
                best_loss, stale = value, 0
                best_offsets = corner_offsets.detach().clone()
            else:
                stale += 1
            if self.early_stopping_patience is not None and stale >= self.early_stopping_patience:
                break

        with torch.no_grad():
            final_matrix_t = _homography_from_four_points(source_corners, target_corners + best_offsets)
            distance_after = float(mean_distance(final_matrix_t))
        final_matrix = final_matrix_t.cpu().numpy().astype(np.float64)
        return RegistrationResult(
            homography=final_matrix / final_matrix[2, 2],
            method=f"{initial.method}_then_correspondence_squareness",
            runtime_ms=(perf_counter() - started) * 1000,
            success=np.isfinite(final_matrix).all(),
            diagnostics={
                "device": str(device),
                "iterations": len(history),
                "loss_history": history,
                "correspondences_used": int(len(points_fixed)),
                "mean_reprojection_distance_before": distance_before,
                "mean_reprojection_distance_after": distance_after,
                "squareness_weight": self.squareness_weight,
                "initial_method": initial.method,
            },
        )


class SimilarityCorrespondenceHomographyRefiner:
    """Refine a homography against correspondences, restricted to a
    similarity transform (rotation + uniform scale + translation, 4 DOF).

    Use this instead of ``CorrespondencePointHomographyRefiner`` when every
    correspondence is spatially clustered in one small region (e.g. a
    single-instrument tip crop with no other shared structure in the
    scene). Such a cluster can reliably constrain 4 DOF but not a full
    8-DOF projective homography: fitting the full homography there
    typically looks correct locally but extrapolates arbitrarily -- and
    badly -- everywhere else in the frame, because nothing in the data
    constrains the perspective terms. A similarity transform structurally
    cannot produce shear or perspective distortion, so its output is
    always exactly square -- no squareness penalty needed, and there is no
    "more aggressive optimization" that fixes the projective case, since
    the missing constraint isn't in the data at all.

    Starts from the closest similarity transform to ``initial.homography``
    (Procrustes-style extraction of rotation+scale from its linear part),
    then refines rotation/scale/translation directly against the
    confidence-weighted mean reprojection distance of the (optionally
    inlier-filtered) correspondences, with a small regularizer pulling
    parameters back toward that starting point.
    """

    def __init__(
        self,
        *,
        iterations: int = 150,
        learning_rate: float = 0.05,
        device: str | None = None,
        regularization: float = 1e-4,
        early_stopping_patience: int | None = 30,
        minimum_delta: float = 1e-6,
        inliers_only: bool = True,
        minimum_correspondences: int = 4,
    ) -> None:
        if iterations <= 0 or learning_rate <= 0:
            raise ValueError("iterations and learning_rate must be positive")
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.device_name = device
        self.regularization = float(regularization)
        self.early_stopping_patience = early_stopping_patience
        self.minimum_delta = float(minimum_delta)
        self.inliers_only = bool(inliers_only)
        self.minimum_correspondences = int(minimum_correspondences)

    def refine(self, initial: RegistrationResult, correspondences) -> RegistrationResult:
        """``correspondences`` is a MatchResult (points_fixed/points_moving/confidence)."""
        import torch

        started = perf_counter()
        points_fixed = np.asarray(correspondences.points_fixed, dtype=np.float64)
        points_moving = np.asarray(correspondences.points_moving, dtype=np.float64)
        confidence = np.asarray(correspondences.confidence, dtype=np.float64)
        inlier_mask = initial.diagnostics.get("inlier_mask") if self.inliers_only else None
        if inlier_mask is not None:
            inlier_mask = np.asarray(inlier_mask, dtype=bool)
            points_fixed, points_moving, confidence = (
                points_fixed[inlier_mask], points_moving[inlier_mask], confidence[inlier_mask],
            )
        if len(points_fixed) < self.minimum_correspondences:
            return initial

        device = torch.device(self.device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        points_fixed_t = torch.as_tensor(points_fixed, dtype=torch.float32, device=device)
        points_moving_t = torch.as_tensor(points_moving, dtype=torch.float32, device=device)
        weight_t = torch.as_tensor(confidence, dtype=torch.float32, device=device)
        weight_t = weight_t / weight_t.sum().clamp_min(1e-8)

        # Rotate/scale about the correspondence cluster's own centroid, not
        # the image origin -- these correspondences sit far from (0, 0) for
        # a tip crop, and parametrizing rotation about a distant pivot
        # couples the rotation and translation gradients so badly that
        # gradient descent barely moves. Centering removes that coupling.
        centroid_moving = points_moving_t.mean(dim=0)

        # Closest similarity (rotation + uniform scale) to the initial
        # homography's linear part, as a warm start -- exact if that part
        # already is a similarity, a reasonable approximation otherwise.
        # translation0 is where that initial homography sends the moving
        # cluster's own centroid, so it starts already near the correct
        # fixed-space location instead of near zero.
        homography = np.asarray(initial.homography, dtype=np.float64)
        homography = homography / homography[2, 2]
        a = (homography[0, 0] + homography[1, 1]) / 2.0
        b = (homography[1, 0] - homography[0, 1]) / 2.0
        scale0 = max(math.hypot(a, b), 1e-6)
        theta0 = math.atan2(b, a)
        initial_matrix_np = torch.as_tensor(homography, dtype=torch.float32, device=device)
        translation0 = _transform_points(initial_matrix_np, centroid_moving.unsqueeze(0)).squeeze(0)

        theta = torch.nn.Parameter(torch.tensor(theta0, dtype=torch.float32, device=device))
        log_scale = torch.nn.Parameter(torch.tensor(math.log(scale0), dtype=torch.float32, device=device))
        translation = torch.nn.Parameter(translation0.clone())
        theta0_t, log_scale0_t, translation0_t = (
            theta.detach().clone(), log_scale.detach().clone(), translation.detach().clone(),
        )
        optimizer = torch.optim.Adam([theta, log_scale, translation], lr=self.learning_rate)

        def matrix_from_params(theta, log_scale, translation):
            scale = torch.exp(log_scale)
            cos, sin = torch.cos(theta), torch.sin(theta)
            linear = torch.stack([
                torch.stack([scale * cos, -scale * sin]),
                torch.stack([scale * sin, scale * cos]),
            ])
            offset = translation - linear @ centroid_moving
            row0 = torch.stack([linear[0, 0], linear[0, 1], offset[0]])
            row1 = torch.stack([linear[1, 0], linear[1, 1], offset[1]])
            row2 = torch.tensor([0.0, 0.0, 1.0], device=translation.device)
            return torch.stack([row0, row1, row2])

        def mean_distance(matrix):
            warped = _transform_points(matrix, points_moving_t)
            distance = (warped - points_fixed_t).norm(dim=1)
            return (weight_t * distance).sum()

        history: list[float] = []
        with torch.no_grad():
            initial_matrix = matrix_from_params(theta, log_scale, translation)
            distance_before = float(mean_distance(initial_matrix))
        best_loss = distance_before
        best_params = (theta0_t.clone(), log_scale0_t.clone(), translation0_t.clone())
        stale = 0

        for _ in range(self.iterations):
            optimizer.zero_grad(set_to_none=True)
            matrix = matrix_from_params(theta, log_scale, translation)
            loss = mean_distance(matrix)
            loss = loss + self.regularization * (
                (theta - theta0_t).square()
                + (log_scale - log_scale0_t).square()
                + (translation - translation0_t).square().sum()
            )
            loss.backward()
            optimizer.step()
            value = float(loss.detach())
            history.append(value)
            if value < best_loss - self.minimum_delta:
                best_loss, stale = value, 0
                best_params = (theta.detach().clone(), log_scale.detach().clone(), translation.detach().clone())
            else:
                stale += 1
            if self.early_stopping_patience is not None and stale >= self.early_stopping_patience:
                break

        with torch.no_grad():
            final_matrix_t = matrix_from_params(*best_params)
            distance_after = float(mean_distance(final_matrix_t))
        final_matrix = final_matrix_t.cpu().numpy().astype(np.float64)
        return RegistrationResult(
            homography=final_matrix / final_matrix[2, 2],
            method=f"{initial.method}_then_similarity_fit",
            runtime_ms=(perf_counter() - started) * 1000,
            success=np.isfinite(final_matrix).all(),
            diagnostics={
                "device": str(device),
                "iterations": len(history),
                "loss_history": history,
                "correspondences_used": int(len(points_fixed)),
                "mean_reprojection_distance_before": distance_before,
                "mean_reprojection_distance_after": distance_after,
                "rotation_degrees": math.degrees(float(best_params[0])),
                "scale": float(torch.exp(best_params[1])),
                "initial_method": initial.method,
            },
        )
