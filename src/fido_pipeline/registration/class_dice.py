"""Differentiable, class-aware semantic-mask homography refinement."""

from __future__ import annotations

import math
from collections.abc import Sequence
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .baseclass import RegistrationResult, TransformRefiner


def _squareness_penalty(points):
    """Scale-invariant right-angle prior on a closed 4-point quad.

    ``points`` are 4 corners in order (TL/TR/BR/BL winding). A simple
    quadrilateral with 4 right angles is necessarily a rectangle, so
    penalizing the cosine of the angle between each pair of consecutive
    edges discourages shear/skew into a parallelogram without constraining
    size or aspect ratio at all. Shared by every homography refiner in this
    package that wants an optional squareness prior.
    """
    edges = points.roll(-1, dims=0) - points
    unit_edges = edges / edges.norm(dim=1, keepdim=True).clamp_min(1e-6)
    cosine = (unit_edges * unit_edges.roll(-1, dims=0)).sum(dim=1)
    return cosine.square().sum()


def _transform_points(matrix, points):
    import torch

    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    result = (matrix @ homogeneous.T).T
    return result[:, :2] / result[:, 2:].clamp_min(1e-6)


def _homography_from_four_points(source, target):
    import torch

    rows, values = [], []
    for (x, y), (u, v) in zip(source, target):
        zero = torch.zeros_like(x)
        one = torch.ones_like(x)
        rows.extend((
            torch.stack((x, y, one, zero, zero, zero, -u * x, -u * y)),
            torch.stack((zero, zero, zero, x, y, one, -v * x, -v * y)),
        ))
        values.extend((u, v))
    parameters = torch.linalg.solve(torch.stack(rows), torch.stack(values))
    one = torch.ones((), dtype=parameters.dtype, device=parameters.device)
    return torch.cat((parameters, one[None])).reshape(3, 3)


class ClassAwareDiceHomographyRefiner(TransformRefiner):
    """Refine moving-to-fixed homography by optimizing Dice per semantic class.

    Unlike Dice on a merged foreground mask, a pixel only contributes positively
    when the same semantic channel overlaps. Optimization happens at
    ``optimization_shape`` while the returned homography remains in the original
    input pixel coordinates.
    """

    def __init__(
        self,
        *,
        iterations: int = 150,
        learning_rate: float = 1.0,
        optimization_shape: tuple[int, int] = (256, 256),
        class_indices: Sequence[int] | None = None,
        class_weights: Sequence[float] | None = None,
        device: str | None = None,
        smooth: float = 1.0,
        regularization: float = 1e-4,
        early_stopping_patience: int | None = 30,
        minimum_delta: float = 1e-5,
        squareness_weight: float = 0.0,
        max_corner_offset_px: float | None = None,
        score_mode: str = "dice",
        precision_recall_beta: float = 0.5,
    ) -> None:
        if iterations <= 0 or learning_rate <= 0:
            raise ValueError("iterations and learning_rate must be positive")
        if min(optimization_shape) <= 1:
            raise ValueError("optimization_shape must contain dimensions > 1")
        if max_corner_offset_px is not None and max_corner_offset_px <= 0:
            raise ValueError("max_corner_offset_px must be positive")
        if score_mode not in ("dice", "precision_recall"):
            raise ValueError(f"score_mode must be 'dice' or 'precision_recall', got {score_mode!r}")
        self.score_mode = score_mode
        # alpha = 1 - precision_recall_beta -- same single-knob convention as
        # keypoint_registration.TipAxisTverskyRegistrar. Only used when
        # score_mode='precision_recall'; ignored (not even read) under 'dice'.
        self.precision_recall_beta = float(precision_recall_beta)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.optimization_shape = tuple(map(int, optimization_shape))
        self.class_indices = None if class_indices is None else tuple(class_indices)
        self.class_weights = None if class_weights is None else tuple(class_weights)
        self.device_name = device
        self.smooth = float(smooth)
        self.regularization = float(regularization)
        self.early_stopping_patience = early_stopping_patience
        self.minimum_delta = float(minimum_delta)
        # Scale-invariant right-angle prior on the 4 warped corners: a simple
        # quadrilateral with 4 right angles is necessarily a rectangle, so
        # this discourages the shear/skew that turns the projection into a
        # parallelogram without constraining size or aspect ratio at all.
        # 0.0 (default) leaves every other refiner's behavior unchanged.
        self.squareness_weight = float(squareness_weight)
        # HARD leash on each corner's movement (in optimization_shape pixels)
        # away from the initial fit, on top of (not instead of) the soft L2
        # `regularization` pull -- unlike regularization, which only
        # discourages large moves, this makes it impossible for the
        # optimizer to wander an unbounded distance from a trusted initial
        # homography while iterating/converging. None (default) = no clamp,
        # the historical behavior.
        self.max_corner_offset_px = None if max_corner_offset_px is None else float(max_corner_offset_px)

    def refine(
        self,
        initial: RegistrationResult,
        fixed: NDArray[np.generic],
        moving: NDArray[np.generic],
    ) -> RegistrationResult:
        """Refine using ``fixed`` and ``moving`` arrays shaped ``(C,H,W)``."""
        import torch
        import torch.nn.functional as functional

        started = perf_counter()
        fixed_np = self._as_probabilities(fixed, "fixed")
        moving_np = self._as_probabilities(moving, "moving")
        if fixed_np.shape[0] != moving_np.shape[0]:
            raise ValueError("fixed and moving must contain the same number of classes")
        indices = self.class_indices or tuple(range(fixed_np.shape[0]))
        if not indices or min(indices) < 0 or max(indices) >= fixed_np.shape[0]:
            raise ValueError("class_indices are empty or outside the available channels")
        fixed_np, moving_np = fixed_np[list(indices)], moving_np[list(indices)]

        device = torch.device(
            self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        output_height, output_width = self.optimization_shape
        fixed_tensor = torch.as_tensor(fixed_np, device=device)[None]
        moving_tensor = torch.as_tensor(moving_np, device=device)[None]
        fixed_tensor = functional.interpolate(
            fixed_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True
        )
        moving_tensor = functional.interpolate(
            moving_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True
        )

        weights = torch.ones(len(indices), device=device)
        if self.class_weights is not None:
            if len(self.class_weights) != len(indices):
                raise ValueError("class_weights length must equal selected class count")
            weights = torch.as_tensor(self.class_weights, dtype=torch.float32, device=device)
        weights = weights / weights.sum().clamp_min(1e-8)

        full_fixed_shape = fixed_np.shape[1:]
        full_moving_shape = moving_np.shape[1:]
        initial_opt = self._rescale_homography(
            initial.homography,
            moving_shape=full_moving_shape,
            fixed_shape=full_fixed_shape,
            target_moving_shape=self.optimization_shape,
            target_fixed_shape=self.optimization_shape,
        )
        source_corners = torch.tensor(
            [[0, 0], [output_width - 1, 0], [output_width - 1, output_height - 1], [0, output_height - 1]],
            dtype=torch.float32,
            device=device,
        )
        initial_matrix = torch.as_tensor(initial_opt, dtype=torch.float32, device=device)
        target_corners = _transform_points(initial_matrix, source_corners).detach()
        corner_offsets = torch.nn.Parameter(torch.zeros((4, 2), device=device))
        optimizer = torch.optim.Adam([corner_offsets], lr=self.learning_rate)

        history: list[float] = []
        best_offsets = corner_offsets.detach().clone()
        stale = 0
        with torch.no_grad():
            before_warp = self._warp(moving_tensor, initial_matrix, self.optimization_shape)
            before_dice = self._per_class_score(fixed_tensor, before_warp)
            best_loss = float(1.0 - torch.sum(weights * before_dice))

        def objective():
            optimizer.zero_grad(set_to_none=True)
            points = target_corners + corner_offsets
            matrix = _homography_from_four_points(source_corners, points)
            warped = self._warp(moving_tensor, matrix, self.optimization_shape)
            dice = self._per_class_score(fixed_tensor, warped)
            loss = 1.0 - torch.sum(weights * dice)
            loss = loss + self.regularization * corner_offsets.square().mean()
            if self.squareness_weight:
                loss = loss + self.squareness_weight * _squareness_penalty(points)
            loss.backward()
            return loss

        for _ in range(self.iterations):
            objective()
            optimizer.step()
            if self.max_corner_offset_px is not None:
                with torch.no_grad():
                    corner_offsets.clamp_(-self.max_corner_offset_px, self.max_corner_offset_px)
            with torch.no_grad():
                evaluated_points = target_corners + corner_offsets
                evaluated_matrix = _homography_from_four_points(
                    source_corners, evaluated_points
                )
                evaluated_warp = self._warp(
                    moving_tensor, evaluated_matrix, self.optimization_shape
                )
                evaluated_dice = self._per_class_score(fixed_tensor, evaluated_warp)
                evaluated_loss = 1.0 - torch.sum(weights * evaluated_dice)
                if self.squareness_weight:
                    evaluated_loss = evaluated_loss + self.squareness_weight * _squareness_penalty(
                        evaluated_points
                    )
                evaluated_loss += self.regularization * corner_offsets.square().mean()
            value = float(evaluated_loss)
            history.append(value)
            if value < best_loss - self.minimum_delta:
                best_loss, stale = value, 0
                best_offsets = corner_offsets.detach().clone()
            else:
                stale += 1
            if self.early_stopping_patience is not None and stale >= self.early_stopping_patience:
                break

        final_opt_tensor = _homography_from_four_points(
            source_corners, target_corners + best_offsets
        )
        with torch.no_grad():
            after_warp = self._warp(moving_tensor, final_opt_tensor, self.optimization_shape)
            after_dice = self._per_class_score(fixed_tensor, after_warp)
        final_opt = final_opt_tensor.detach().cpu().numpy().astype(np.float64)
        final_full = self._rescale_homography(
            final_opt,
            moving_shape=self.optimization_shape,
            fixed_shape=self.optimization_shape,
            target_moving_shape=full_moving_shape,
            target_fixed_shape=full_fixed_shape,
        )
        return RegistrationResult(
            homography=final_full / final_full[2, 2],
            method="class_aware_soft_dice",
            runtime_ms=(perf_counter() - started) * 1000,
            success=np.isfinite(final_full).all(),
            diagnostics={
                "device": str(device),
                "iterations": len(history),
                "optimization_shape": self.optimization_shape,
                "selected_class_indices": indices,
                "loss_history": history,
                "dice_before": before_dice.detach().cpu().numpy(),
                "dice_after": after_dice.detach().cpu().numpy(),
                "mean_dice_before": float(torch.sum(weights * before_dice)),
                "mean_dice_after": float(torch.sum(weights * after_dice)),
                "initial_method": initial.method,
            },
        )

    @staticmethod
    def _as_probabilities(value: NDArray[np.generic], name: str) -> NDArray[np.float32]:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 3:
            raise ValueError(f"{name} must have shape (C,H,W)")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values")
        maximum = float(array.max(initial=0))
        if maximum > 1:
            array = array / 255.0
        return np.clip(array, 0, 1)

    @staticmethod
    def _per_class_dice(fixed, warped, smooth: float):
        dimensions = (0, 2, 3)
        intersection = (fixed * warped).sum(dim=dimensions)
        denominator = fixed.sum(dim=dimensions) + warped.sum(dim=dimensions)
        return (2 * intersection + smooth) / (denominator + smooth)

    @staticmethod
    def _per_class_precision_recall(fixed, warped, smooth: float, alpha: float, beta: float):
        """Soft precision/recall score, each normalized by its OWN mask's
        extent (unlike plain Dice's single shared denominator) -- alpha
        weights precision (does the warped mask avoid covering area the
        fixed mask doesn't have), beta weights recall (does the warped mask
        avoid MISSING area the fixed mask does have). Differentiable, same
        (fixed, warped) probability-tensor convention as ``_per_class_dice``,
        so it drops into the exact same gradient-descent loop unchanged."""
        dimensions = (0, 2, 3)
        intersection = (fixed * warped).sum(dim=dimensions)
        precision = (intersection + smooth) / (warped.sum(dim=dimensions) + smooth)
        recall = (intersection + smooth) / (fixed.sum(dim=dimensions) + smooth)
        return alpha * precision + beta * recall

    def _per_class_score(self, fixed, warped):
        """Dispatches on ``self.score_mode`` -- 'dice' (default, historical
        behavior, unaffected by this method existing at all) or
        'precision_recall' (``self.precision_recall_beta`` weights recall,
        ``1 - self.precision_recall_beta`` weights precision)."""
        if self.score_mode == "dice":
            return self._per_class_dice(fixed, warped, self.smooth)
        alpha = 1.0 - self.precision_recall_beta
        return self._per_class_precision_recall(fixed, warped, self.smooth, alpha, self.precision_recall_beta)

    @staticmethod
    def _warp(moving, moving_to_fixed, output_shape):
        import torch
        import torch.nn.functional as functional

        height, width = output_shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=moving.device, dtype=moving.dtype),
            torch.arange(width, device=moving.device, dtype=moving.dtype),
            indexing="ij",
        )
        fixed_points = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3).T
        inverse = torch.linalg.inv(moving_to_fixed)
        source = inverse @ fixed_points
        source = source[:2] / source[2:].clamp_min(1e-6)
        moving_height, moving_width = moving.shape[-2:]
        grid_x = 2 * source[0] / max(moving_width - 1, 1) - 1
        grid_y = 2 * source[1] / max(moving_height - 1, 1) - 1
        grid = torch.stack((grid_x, grid_y), dim=-1).reshape(1, height, width, 2)
        return functional.grid_sample(
            moving, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )

    @staticmethod
    def _rescale_homography(
        homography,
        *,
        moving_shape,
        fixed_shape,
        target_moving_shape,
        target_fixed_shape,
    ):
        def scale(source_shape, target_shape):
            source_h, source_w = source_shape
            target_h, target_w = target_shape
            return np.diag([target_w / source_w, target_h / source_h, 1.0])

        moving_scale = scale(moving_shape, target_moving_shape)
        fixed_scale = scale(fixed_shape, target_fixed_shape)
        return fixed_scale @ np.asarray(homography, dtype=np.float64) @ np.linalg.inv(moving_scale)


class SimilarityDiceHomographyRefiner(TransformRefiner):
    """Refine moving-to-fixed homography by optimizing Dice per semantic
    class, restricted to a similarity transform (rotation + uniform scale +
    translation, 4 DOF).

    Same per-class Dice objective as ``ClassAwareDiceHomographyRefiner``,
    but letting each of the 4 corners move independently (its parametrization)
    can reintroduce exactly the shear/perspective distortion a
    similarity-constrained initial fit (``SimilarityHomographyEstimator`` /
    ``SimilarityCorrespondenceHomographyRefiner``) was built to avoid --
    appropriate when the active mask region is small/localized (e.g. a
    single instrument, no other shared structure) and the initial fit is
    already a trusted similarity transform this should only polish, not
    re-distort. The output is always exactly square by construction.
    ``max_corner_offset_px`` additionally hard-bounds (on top of the usual
    soft ``regularization``) how far the rotated/scaled corners may move
    from the initial fit's own corners.
    """

    def __init__(
        self,
        *,
        iterations: int = 150,
        learning_rate: float = 0.05,
        optimization_shape: tuple[int, int] = (256, 256),
        class_indices: Sequence[int] | None = None,
        class_weights: Sequence[float] | None = None,
        device: str | None = None,
        smooth: float = 1.0,
        regularization: float = 1e-4,
        early_stopping_patience: int | None = 30,
        minimum_delta: float = 1e-5,
        max_corner_offset_px: float | None = None,
    ) -> None:
        if iterations <= 0 or learning_rate <= 0:
            raise ValueError("iterations and learning_rate must be positive")
        if min(optimization_shape) <= 1:
            raise ValueError("optimization_shape must contain dimensions > 1")
        if max_corner_offset_px is not None and max_corner_offset_px <= 0:
            raise ValueError("max_corner_offset_px must be positive")
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.optimization_shape = tuple(map(int, optimization_shape))
        self.class_indices = None if class_indices is None else tuple(class_indices)
        self.class_weights = None if class_weights is None else tuple(class_weights)
        self.device_name = device
        self.smooth = float(smooth)
        self.regularization = float(regularization)
        self.early_stopping_patience = early_stopping_patience
        self.minimum_delta = float(minimum_delta)
        self.max_corner_offset_px = None if max_corner_offset_px is None else float(max_corner_offset_px)

    def refine(
        self,
        initial: RegistrationResult,
        fixed: NDArray[np.generic],
        moving: NDArray[np.generic],
    ) -> RegistrationResult:
        """Refine using ``fixed`` and ``moving`` arrays shaped ``(C,H,W)``."""
        import torch
        import torch.nn.functional as functional

        started = perf_counter()
        fixed_np = ClassAwareDiceHomographyRefiner._as_probabilities(fixed, "fixed")
        moving_np = ClassAwareDiceHomographyRefiner._as_probabilities(moving, "moving")
        if fixed_np.shape[0] != moving_np.shape[0]:
            raise ValueError("fixed and moving must contain the same number of classes")
        indices = self.class_indices or tuple(range(fixed_np.shape[0]))
        if not indices or min(indices) < 0 or max(indices) >= fixed_np.shape[0]:
            raise ValueError("class_indices are empty or outside the available channels")
        fixed_np, moving_np = fixed_np[list(indices)], moving_np[list(indices)]

        device = torch.device(
            self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        fixed_tensor = torch.as_tensor(fixed_np, device=device)[None]
        moving_tensor = torch.as_tensor(moving_np, device=device)[None]
        fixed_tensor = functional.interpolate(
            fixed_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True
        )
        moving_tensor = functional.interpolate(
            moving_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True
        )

        weights = torch.ones(len(indices), device=device)
        if self.class_weights is not None:
            if len(self.class_weights) != len(indices):
                raise ValueError("class_weights length must equal selected class count")
            weights = torch.as_tensor(self.class_weights, dtype=torch.float32, device=device)
        weights = weights / weights.sum().clamp_min(1e-8)

        full_fixed_shape = fixed_np.shape[1:]
        full_moving_shape = moving_np.shape[1:]
        initial_opt = ClassAwareDiceHomographyRefiner._rescale_homography(
            initial.homography,
            moving_shape=full_moving_shape,
            fixed_shape=full_fixed_shape,
            target_moving_shape=self.optimization_shape,
            target_fixed_shape=self.optimization_shape,
        )

        # Rotate/scale about the moving mask's own foreground-weighted
        # centroid, not the canvas origin -- the active class typically
        # occupies a small, off-center region (e.g. one instrument), and
        # parametrizing rotation about a distant pivot couples the rotation
        # and translation gradients badly, just as with a clustered
        # correspondence set.
        height, width = self.optimization_shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        support = moving_tensor[0].amax(dim=0)
        support_mass = support.sum().clamp_min(1e-6)
        centroid_moving = torch.stack([
            (support * xx).sum() / support_mass, (support * yy).sum() / support_mass,
        ])

        a = (initial_opt[0, 0] + initial_opt[1, 1]) / 2.0
        b = (initial_opt[1, 0] - initial_opt[0, 1]) / 2.0
        scale0 = max(math.hypot(a, b), 1e-6)
        theta0 = math.atan2(b, a)
        initial_matrix_t = torch.as_tensor(initial_opt, dtype=torch.float32, device=device)
        translation0 = _transform_points(initial_matrix_t, centroid_moving.unsqueeze(0)).squeeze(0)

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

        def corner_offset_from_initial(matrix):
            source_corners = torch.tensor(
                [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                dtype=torch.float32, device=device,
            )
            initial_points = _transform_points(initial_matrix_t, source_corners)
            current_points = _transform_points(matrix, source_corners)
            return (current_points - initial_points).norm(dim=1).max()

        def dice_loss(matrix):
            warped = ClassAwareDiceHomographyRefiner._warp(moving_tensor, matrix, self.optimization_shape)
            dice = ClassAwareDiceHomographyRefiner._per_class_dice(fixed_tensor, warped, self.smooth)
            return 1.0 - torch.sum(weights * dice), dice

        history: list[float] = []
        with torch.no_grad():
            initial_matrix = matrix_from_params(theta, log_scale, translation)
            before_loss, before_dice = dice_loss(initial_matrix)
        best_loss = float(before_loss)
        best_params = (theta0_t.clone(), log_scale0_t.clone(), translation0_t.clone())
        stale = 0

        for _ in range(self.iterations):
            optimizer.zero_grad(set_to_none=True)
            matrix = matrix_from_params(theta, log_scale, translation)
            loss, _ = dice_loss(matrix)
            loss = loss + self.regularization * (
                (theta - theta0_t).square()
                + (log_scale - log_scale0_t).square()
                + (translation - translation0_t).square().sum()
            )
            loss.backward()
            optimizer.step()
            if self.max_corner_offset_px is not None:
                with torch.no_grad():
                    matrix = matrix_from_params(theta, log_scale, translation)
                    excess = corner_offset_from_initial(matrix) - self.max_corner_offset_px
                    if excess > 0:
                        # Shrink scale/translation deviation proportionally
                        # rather than clamping each parameter independently
                        # (they jointly determine corner displacement).
                        shrink = self.max_corner_offset_px / (self.max_corner_offset_px + excess)
                        theta.data = theta0_t + (theta.data - theta0_t) * shrink
                        log_scale.data = log_scale0_t + (log_scale.data - log_scale0_t) * shrink
                        translation.data = translation0_t + (translation.data - translation0_t) * shrink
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
            final_opt_tensor = matrix_from_params(*best_params)
            after_loss, after_dice = dice_loss(final_opt_tensor)
        final_opt = final_opt_tensor.detach().cpu().numpy().astype(np.float64)
        final_full = ClassAwareDiceHomographyRefiner._rescale_homography(
            final_opt,
            moving_shape=self.optimization_shape,
            fixed_shape=self.optimization_shape,
            target_moving_shape=full_moving_shape,
            target_fixed_shape=full_fixed_shape,
        )
        return RegistrationResult(
            homography=final_full / final_full[2, 2],
            method="similarity_dice",
            runtime_ms=(perf_counter() - started) * 1000,
            success=np.isfinite(final_full).all(),
            diagnostics={
                "device": str(device),
                "iterations": len(history),
                "optimization_shape": self.optimization_shape,
                "selected_class_indices": indices,
                "loss_history": history,
                "dice_before": before_dice.detach().cpu().numpy(),
                "dice_after": after_dice.detach().cpu().numpy(),
                "mean_dice_before": float(torch.sum(weights * before_dice)),
                "mean_dice_after": float(torch.sum(weights * after_dice)),
                "rotation_degrees": math.degrees(float(best_params[0])),
                "scale": float(torch.exp(best_params[1])),
                "initial_method": initial.method,
            },
        )
