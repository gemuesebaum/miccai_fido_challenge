"""GPU-parallel PSO-based similarity homography refinement.

Complements ``SimilarityDiceHomographyRefiner`` (Adam/gradient-descent local
polish): ``PSORangeAnalyzer.suggested_pso_bounds`` (see
``fido_pipeline.benchmarking.refinement_and_pso_analysis``) measured the
tool_only branch's residual-to-GT search range as wide enough to include a
discrete ~180 degree flip ambiguity, not a small local dent gradient descent
can reliably climb out of -- exactly the non-convex, wide-basin regime PSO is
for.

Ported from the batched torch-native PSO in the sibling rempe_plus_plus
project (``rempe_plus_plus.optimizers.torch_pso.TorchParticleSwarmOptimizer``):
same global-best update rule (inertia + cognitive + social terms, velocity
clamped to a fraction of the search span, positions clamped to bounds). The
objective here is the same per-class Dice used by
``ClassAwareDiceHomographyRefiner``, but evaluated for the ENTIRE swarm in
one batched ``grid_sample``/``linalg.inv`` call per iteration rather than one
call per particle -- that batching is what makes thousands of PSO particles
practical per registration call.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .baseclass import RegistrationResult, TransformRefiner
from .class_dice import ClassAwareDiceHomographyRefiner, _transform_points


@dataclass(frozen=True, slots=True)
class SimilarityPSOBounds:
    """Search half-width/range per similarity parameter, in FULL-resolution
    pixel units (not the refiner's internal ``optimization_shape``).

    Matches the ``bounds`` value of
    ``fido_pipeline.benchmarking.PSORangeAnalyzer.suggested_pso_bounds``
    exactly -- ``from_suggested_pso_bounds`` accepts that dict directly, so
    a notebook's measured range can be handed straight to the refiner.
    """

    translation_x_px: float
    translation_y_px: float
    rotation_deg: float
    scale_ratio_range: tuple[float, float]

    @classmethod
    def from_suggested_pso_bounds(cls, bounds: dict) -> "SimilarityPSOBounds":
        return cls(
            translation_x_px=float(bounds["translation_x_px"]["±"]),
            translation_y_px=float(bounds["translation_y_px"]["±"]),
            rotation_deg=float(bounds["rotation_deg"]["±"]),
            scale_ratio_range=tuple(float(v) for v in bounds["scale_x"]["scale_ratio_range"]),
        )


class SimilarityPSOHomographyRefiner(TransformRefiner):
    """PSO search over a similarity transform (rotation + uniform scale +
    translation, 4 DOF), maximizing per-class Dice against ``fixed``.

    Memory scales with ``swarm_size * prod(optimization_shape)`` (every
    particle's warped mask is materialized at once) -- shrink one or the
    other if this runs out of device memory.
    """

    def __init__(
        self,
        *,
        bounds: SimilarityPSOBounds,
        swarm_size: int = 512,
        max_iters: int = 150,
        n_swarms: int = 1,
        c1: float = 1.5,
        c2: float = 1.5,
        inertia: float = 0.6,
        velocity_clamp_fraction: float | None = 0.5,
        optimization_shape: tuple[int, int] = (256, 256),
        class_indices: Sequence[int] | None = None,
        class_weights: Sequence[float] | None = None,
        device: str | None = None,
        smooth: float = 1.0,
        early_stopping: bool = True,
        early_stopping_patience: int = 25,
        early_stopping_threshold: float = 1e-5,
        random_seed: int | None = None,
        verbose: bool = False,
    ) -> None:
        if swarm_size <= 0 or max_iters <= 0 or n_swarms <= 0:
            raise ValueError("swarm_size, max_iters, and n_swarms must be positive")
        if min(optimization_shape) <= 1:
            raise ValueError("optimization_shape must contain dimensions > 1")
        self.bounds = bounds
        self.swarm_size = int(swarm_size)
        self.max_iters = int(max_iters)
        self.n_swarms = int(n_swarms)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.inertia = float(inertia)
        self.velocity_clamp_fraction = (
            None if velocity_clamp_fraction is None else float(velocity_clamp_fraction)
        )
        self.optimization_shape = tuple(map(int, optimization_shape))
        self.class_indices = None if class_indices is None else tuple(class_indices)
        self.class_weights = None if class_weights is None else tuple(class_weights)
        self.device_name = device
        self.smooth = float(smooth)
        self.early_stopping = bool(early_stopping)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_threshold = float(early_stopping_threshold)
        self.random_seed = random_seed
        self.verbose = bool(verbose)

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
        dtype = torch.float32
        fixed_tensor = torch.as_tensor(fixed_np, device=device, dtype=dtype)[None]
        moving_tensor = torch.as_tensor(moving_np, device=device, dtype=dtype)[None]
        fixed_tensor = functional.interpolate(
            fixed_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True,
        )
        moving_tensor = functional.interpolate(
            moving_tensor, size=self.optimization_shape, mode="bilinear", align_corners=True,
        )

        weights = torch.ones(len(indices), device=device, dtype=dtype)
        if self.class_weights is not None:
            if len(self.class_weights) != len(indices):
                raise ValueError("class_weights length must equal selected class count")
            weights = torch.as_tensor(self.class_weights, dtype=dtype, device=device)
        weights = weights / weights.sum().clamp_min(1e-8)

        full_fixed_shape = fixed_np.shape[1:]
        full_moving_shape = moving_np.shape[1:]
        initial_opt = ClassAwareDiceHomographyRefiner._rescale_homography(
            initial.homography,
            moving_shape=full_moving_shape, fixed_shape=full_fixed_shape,
            target_moving_shape=self.optimization_shape, target_fixed_shape=self.optimization_shape,
        )

        # Same rotate/scale-about-the-moving-mask's-own-centroid parametrization
        # as SimilarityDiceHomographyRefiner: the active class is typically a
        # small, off-center blob, and pivoting at the canvas origin badly
        # couples the rotation and translation search dimensions.
        opt_height, opt_width = self.optimization_shape
        yy, xx = torch.meshgrid(
            torch.arange(opt_height, device=device, dtype=dtype),
            torch.arange(opt_width, device=device, dtype=dtype),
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
        initial_matrix_t = torch.as_tensor(initial_opt, dtype=dtype, device=device)
        translation0 = _transform_points(initial_matrix_t, centroid_moving.unsqueeze(0)).squeeze(0)

        # Bounds, rescaled from full-resolution pixels to optimization_shape
        # pixels (translation only -- rotation/log-scale are resolution-free).
        pixel_scale_x = opt_width / full_fixed_shape[1]
        pixel_scale_y = opt_height / full_fixed_shape[0]
        low_ratio, high_ratio = self.bounds.scale_ratio_range
        if not (0 < low_ratio <= 1 <= high_ratio):
            raise ValueError("scale_ratio_range must satisfy 0 < low <= 1 <= high")
        center = torch.stack([
            torch.as_tensor(theta0, device=device, dtype=dtype),
            torch.as_tensor(math.log(scale0), device=device, dtype=dtype),
            translation0[0], translation0[1],
        ])
        half_widths = torch.tensor([
            math.radians(self.bounds.rotation_deg),
            max(abs(math.log(low_ratio)), abs(math.log(high_ratio))),
            self.bounds.translation_x_px * pixel_scale_x,
            self.bounds.translation_y_px * pixel_scale_y,
        ], device=device, dtype=dtype)
        lower, upper = center - half_widths, center + half_widths

        def matrix_from_params(params: torch.Tensor) -> torch.Tensor:
            """params: (S,4) = [theta, log_scale, tx, ty] -> (S,3,3)."""
            theta, log_scale, tx, ty = params.unbind(dim=1)
            scale = torch.exp(log_scale)
            cos, sin = torch.cos(theta), torch.sin(theta)
            zero, one = torch.zeros_like(theta), torch.ones_like(theta)
            linear = torch.stack([
                torch.stack([scale * cos, -scale * sin], dim=1),
                torch.stack([scale * sin, scale * cos], dim=1),
            ], dim=1)  # (S,2,2)
            offset = torch.stack([tx, ty], dim=1) - torch.einsum("sij,j->si", linear, centroid_moving)
            row2 = torch.stack([zero, zero, one], dim=1)
            return torch.cat(
                [torch.cat([linear, offset.unsqueeze(-1)], dim=2), row2.unsqueeze(1)], dim=1,
            )

        fixed_points = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3)

        def batched_dice_loss(params: torch.Tensor) -> torch.Tensor:
            """params: (S,4) -> per-particle weighted Dice loss (S,)."""
            swarm = params.shape[0]
            matrices = matrix_from_params(params)
            inverse = torch.linalg.inv(matrices)  # (S,3,3)
            source = torch.einsum("sij,pj->spi", inverse, fixed_points)  # (S,P,3)
            source = source[..., :2] / source[..., 2:].clamp_min(1e-6)
            grid_x = 2 * source[..., 0] / max(opt_width - 1, 1) - 1
            grid_y = 2 * source[..., 1] / max(opt_height - 1, 1) - 1
            grid = torch.stack((grid_x, grid_y), dim=-1).reshape(swarm, opt_height, opt_width, 2)
            warped = functional.grid_sample(
                moving_tensor.expand(swarm, -1, -1, -1), grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            )
            dims = (2, 3)
            intersection = (fixed_tensor * warped).sum(dim=dims)
            denominator = fixed_tensor.sum(dim=dims) + warped.sum(dim=dims)
            dice = (2 * intersection + self.smooth) / (denominator + self.smooth)  # (S,C)
            return 1.0 - (dice * weights).sum(dim=1)

        if self.random_seed is not None:
            torch.manual_seed(int(self.random_seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(self.random_seed))

        with torch.no_grad():
            before_loss = batched_dice_loss(center.unsqueeze(0))[0]

            best_overall_cost = torch.tensor(float("inf"), device=device, dtype=dtype)
            best_overall_params = center.clone()
            swarm_metadata = []
            for swarm_index in range(self.n_swarms):
                cost, params, metadata = self._run_single_swarm(
                    batched_dice_loss, lower, upper, center if swarm_index == 0 else None,
                )
                swarm_metadata.append(metadata)
                if cost < best_overall_cost:
                    best_overall_cost, best_overall_params = cost, params
                if self.verbose:
                    print(f"PSO swarm {swarm_index + 1}/{self.n_swarms}: cost={float(cost):.6f}")

            final_matrix = matrix_from_params(best_overall_params.unsqueeze(0))[0]
            after_loss = batched_dice_loss(best_overall_params.unsqueeze(0))[0]

        final_opt = final_matrix.detach().cpu().numpy().astype(np.float64)
        final_full = ClassAwareDiceHomographyRefiner._rescale_homography(
            final_opt,
            moving_shape=self.optimization_shape, fixed_shape=self.optimization_shape,
            target_moving_shape=full_moving_shape, target_fixed_shape=full_fixed_shape,
        )
        return RegistrationResult(
            homography=final_full / final_full[2, 2],
            method="similarity_pso_dice",
            runtime_ms=(perf_counter() - started) * 1000,
            success=bool(np.isfinite(final_full).all()),
            diagnostics={
                "device": str(device),
                "swarm_size": self.swarm_size, "max_iters": self.max_iters, "n_swarms": self.n_swarms,
                "selected_class_indices": indices,
                "mean_dice_before": float(1.0 - before_loss),
                "mean_dice_after": float(1.0 - after_loss),
                "rotation_degrees": math.degrees(float(best_overall_params[0])),
                "scale": float(torch.exp(best_overall_params[1])),
                "swarm_metadata": swarm_metadata,
                "bounds": {
                    "translation_x_px": self.bounds.translation_x_px,
                    "translation_y_px": self.bounds.translation_y_px,
                    "rotation_deg": self.bounds.rotation_deg,
                    "scale_ratio_range": list(self.bounds.scale_ratio_range),
                },
                "initial_method": initial.method,
            },
        )

    def _run_single_swarm(self, objective, lower, upper, seed_params):
        import torch

        span = upper - lower
        positions = lower + torch.rand(
            (self.swarm_size, 4), device=lower.device, dtype=lower.dtype,
        ) * span
        if seed_params is not None:
            positions[0] = seed_params
        velocities = torch.zeros_like(positions)
        personal_best_positions = positions.clone()
        personal_best_costs = objective(positions)
        best_index = torch.argmin(personal_best_costs)
        global_best_cost = personal_best_costs[best_index].clone()
        global_best_position = personal_best_positions[best_index].clone()
        vmax = None if self.velocity_clamp_fraction is None else span * self.velocity_clamp_fraction
        no_improvement_iters = 0
        stopped_early = False
        iterations_run = 0

        for iteration in range(self.max_iters):
            iterations_run = iteration + 1
            r1, r2 = torch.rand_like(positions), torch.rand_like(positions)
            velocities = (
                self.inertia * velocities
                + self.c1 * r1 * (personal_best_positions - positions)
                + self.c2 * r2 * (global_best_position.unsqueeze(0) - positions)
            )
            if vmax is not None:
                velocities = torch.clamp(velocities, -vmax, vmax)
            positions = torch.clamp(positions + velocities, lower, upper)
            costs = objective(positions)

            improved = costs < personal_best_costs
            personal_best_costs = torch.where(improved, costs, personal_best_costs)
            personal_best_positions = torch.where(improved[:, None], positions, personal_best_positions)

            best_index = torch.argmin(personal_best_costs)
            candidate_cost = personal_best_costs[best_index]
            previous_best_cost = global_best_cost.clone()
            if candidate_cost < global_best_cost:
                global_best_cost = candidate_cost.clone()
                global_best_position = personal_best_positions[best_index].clone()

            improvement = previous_best_cost - global_best_cost
            no_improvement_iters = (
                no_improvement_iters + 1 if improvement <= self.early_stopping_threshold else 0
            )
            if self.early_stopping and no_improvement_iters >= self.early_stopping_patience:
                stopped_early = True
                break
            if self.verbose and (
                iteration == 0 or iteration == self.max_iters - 1
                or (iteration + 1) % max(1, self.max_iters // 10) == 0
            ):
                print(f"  iter {iteration + 1}/{self.max_iters}: cost={float(global_best_cost):.6f}")

        return global_best_cost, global_best_position, {
            "iterations_run": iterations_run, "stopped_early": stopped_early,
        }
