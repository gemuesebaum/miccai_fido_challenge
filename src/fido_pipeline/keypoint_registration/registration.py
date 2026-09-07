"""Tip pins translation, axis pins rotation, Tversky picks the free scale
(and optionally a small anchor slide along the ray AND/OR a small rotation
offset around the axis-derived angle) -- notebook 34's constrained-
similarity idea, generalized to predicted (not GT) tip+ray, plus two
independent +/-N relaxations of the two "pinned" constraints.

``anchor_slide_bound_px<=0`` and/or ``rotation_range_deg<=0`` collapse the
corresponding dimension to a single fixed point (shift=0 and/or dtheta=0)
with no extra branching -- both-zero reproduces notebook 34's exact-pin
version exactly; either alone reproduces the single-dimension search; both
nonzero jointly searches a (scale, shift, dtheta) grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from .baseclass import Registrar
from .results import ModalityResult, RegistrationFit


@dataclass(slots=True)
class TipAxisTverskyRegistrar(Registrar):
    """``score_mode='tversky'`` (default): ``TP / (TP + tversky_alpha*FP +
    tversky_beta*FN)`` -- raw pixel counts sharing one denominator, so if
    the fixed (CF) and moving (OCT) masks have very different absolute
    extents (e.g. CF genuinely shows more of the same tool), FN/FP counts
    that scale with one mask's own size can dominate regardless of
    tversky_alpha/tversky_beta, biasing scale one way or the other for
    reasons that have nothing to do with fit quality.

    ``score_mode='precision_recall'``: ``tversky_alpha*precision +
    tversky_beta*recall``, where ``precision = TP/(TP+FP)`` and
    ``recall = TP/(TP+FN)`` are each already normalized by their OWN
    mask's extent before combining -- a 50% coverage scores 0.5 whether
    the mask has 500 or 50,000 pixels, so a size asymmetry between the two
    masks can no longer dominate the score the way it can under
    ``'tversky'``. Same ``tversky_alpha``/``tversky_beta`` fields either
    way, just reinterpreted as precision/recall weights in this mode.
    """

    tversky_alpha: float = 1.0
    tversky_beta: float = 0.0
    score_mode: str = "tversky"  # 'tversky' | 'precision_recall'
    scale_search_bounds: tuple[float, float] = (0.1, 30.0)
    scale_grid_size: int = 600
    anchor_slide_bound_px: float = 0.0    # 0 disables sliding -- exact tip-pin, matches notebook 34's version
    anchor_slide_grid_size: int = 41      # odd, so 0 is an exact grid point -- ~0.5px resolution over the full +/- bound
    rotation_range_deg: float = 0.0       # 0 disables rotation wiggle -- exact axis-derived rotation
    rotation_grid_size: int = 21          # odd, so 0 is an exact grid point
    search_max_dimension_px: int = 256
    """Every (scale, shift, dtheta) combination re-warps the moving mask from
    scratch, so with translation and/or rotation enabled the grid search
    issues tens of thousands of ``cv2.warpPerspective`` calls per case
    (``anchor_slide_grid_size`` x ``scale_grid_size``, plus a further
    ``rotation_grid_size`` factor when both wiggles are on). At the pipeline's
    native CF resolution (1024x1024) this measured 83s for a SINGLE case's
    fit -- for an HPO sweep over 50 cases x hundreds of trials, that's the
    difference between finishing and never finishing. The scoring canvas is
    downsampled to at most this many pixels per side (both masks, via
    ``cv2.resize``/``INTER_NEAREST``, aspect preserved) purely for the
    warp-and-count loop above; ``homography_for`` -- and therefore the
    returned ``RegistrationFit.homography`` -- is built directly from the
    full-resolution tip/axis geometry and never reads back from this raster,
    so downsampling only changes how expensive the search is, not what it
    finds (Tversky/precision-recall are coverage RATIOS, essentially
    resolution-invariant for masks this size). ``<=0`` disables downsampling
    (the original, full-resolution behavior)."""

    def fit(self, cf: ModalityResult, oct_: ModalityResult) -> RegistrationFit:
        cf_tip, cf_direction = cf.tip.point, cf.ray.direction
        oct_tip, oct_direction = oct_.tip.point, oct_.ray.direction
        fixed_height, fixed_width = cf.tool_mask.shape
        moving_height, moving_width = oct_.tool_mask.shape

        if self.search_max_dimension_px and self.search_max_dimension_px > 0:
            fixed_scale = min(1.0, self.search_max_dimension_px / max(fixed_height, fixed_width))
            moving_scale = min(1.0, self.search_max_dimension_px / max(moving_height, moving_width))
        else:
            fixed_scale = moving_scale = 1.0
        search_width = max(1, round(fixed_width * fixed_scale))
        search_height = max(1, round(fixed_height * fixed_scale))
        moving_search_width = max(1, round(moving_width * moving_scale))
        moving_search_height = max(1, round(moving_height * moving_scale))
        fixed_mask_search = cv2.resize(
            cf.tool_mask.astype(np.uint8), (search_width, search_height), interpolation=cv2.INTER_NEAREST,
        ) > 0
        moving_mask_search = cv2.resize(
            oct_.tool_mask.astype(np.uint8), (moving_search_width, moving_search_height),
            interpolation=cv2.INTER_NEAREST,
        )
        # homography_for(...) maps full-res OCT pixel coords -> full-res CF
        # pixel coords; to reuse it against the downsampled rasters above,
        # upscale a downsampled-moving coordinate back to full-res OCT space
        # first (1/moving_scale), then downscale the full-res CF result into
        # downsampled-fixed space (fixed_scale) -- composed once here since
        # neither scale factor changes across the whole grid search.
        scale_to_search_fixed = np.diag([fixed_scale, fixed_scale, 1.0])
        scale_from_search_moving = np.diag([1.0 / moving_scale, 1.0 / moving_scale, 1.0])

        theta = np.arctan2(cf_direction[1], cf_direction[0]) - np.arctan2(oct_direction[1], oct_direction[0])

        def rotation_matrix_for(dtheta: float) -> np.ndarray:
            local_theta = theta + dtheta
            cos_t, sin_t = np.cos(local_theta), np.sin(local_theta)
            return np.array([[cos_t, -sin_t], [sin_t, cos_t]])

        def anchor(shift: float) -> np.ndarray:
            return oct_tip + shift * oct_direction

        def homography_for(scale: float, shift: float, dtheta: float) -> np.ndarray:
            linear = scale * rotation_matrix_for(dtheta)
            translation = cf_tip - linear @ anchor(shift)
            homography = np.eye(3)
            homography[:2, :2] = linear
            homography[:2, 2] = translation
            return homography

        if self.score_mode not in ("tversky", "precision_recall"):
            raise ValueError("score_mode must be 'tversky' or 'precision_recall'")

        def tversky(scale: float, shift: float, dtheta: float) -> float:
            search_homography = scale_to_search_fixed @ homography_for(scale, shift, dtheta) @ scale_from_search_moving
            warped = cv2.warpPerspective(
                moving_mask_search, search_homography,
                (search_width, search_height), flags=cv2.INTER_NEAREST,
            ) > 0
            fixed_mask = fixed_mask_search
            true_positive = np.logical_and(warped, fixed_mask).sum()
            false_positive = np.logical_and(warped, ~fixed_mask).sum()
            false_negative = np.logical_and(~warped, fixed_mask).sum()
            if self.score_mode == "precision_recall":
                precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
                recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
                return self.tversky_alpha * precision + self.tversky_beta * recall
            denominator = true_positive + self.tversky_alpha * false_positive + self.tversky_beta * false_negative
            return true_positive / denominator if denominator else 0.0

        scale_grid = np.geomspace(*self.scale_search_bounds, self.scale_grid_size)

        def best_scale_at(shift: float, dtheta: float) -> tuple[float, float]:
            grid = np.array([tversky(s, shift, dtheta) for s in scale_grid])
            grid_best = int(np.argmax(grid))
            refined = minimize_scalar(
                lambda s: -tversky(s, shift, dtheta),
                bounds=(scale_grid[max(grid_best - 1, 0)], scale_grid[min(grid_best + 1, len(scale_grid) - 1)]),
                method="bounded",
            )
            return float(refined.x), float(-refined.fun)

        # Memoized: the main (shift, dtheta) sweep below and the two marginal
        # curves overlap completely whenever one dimension is disabled (its
        # grid degenerates to a single [0.0], already covered by the sweep) --
        # this avoids doubling the cost in the common single-dimension case.
        cache: dict[tuple[float, float], tuple[float, float]] = {}

        def cached_best_scale_at(shift: float, dtheta: float) -> tuple[float, float]:
            key = (shift, dtheta)
            if key not in cache:
                cache[key] = best_scale_at(shift, dtheta)
            return cache[key]

        scale_score_grid = np.array([tversky(s, 0.0, 0.0) for s in scale_grid])  # shift=0, dtheta=0 reference curve

        translation_enabled = self.anchor_slide_bound_px > 0
        rotation_enabled = self.rotation_range_deg > 0

        shift_values = (
            np.linspace(-self.anchor_slide_bound_px, self.anchor_slide_bound_px, self.anchor_slide_grid_size)
            if translation_enabled else np.array([0.0])
        )
        rotation_values_deg = (
            np.linspace(-self.rotation_range_deg, self.rotation_range_deg, self.rotation_grid_size)
            if rotation_enabled else np.array([0.0])
        )
        rotation_values_rad = np.radians(rotation_values_deg)

        best_scale = best_shift = best_dtheta = best_score = None
        for shift in shift_values:
            for dtheta in rotation_values_rad:
                scale, score = cached_best_scale_at(shift, dtheta)
                if best_score is None or score > best_score:
                    best_scale, best_shift, best_dtheta, best_score = scale, shift, dtheta, score

        shift_grid = shift_score_grid = None
        if translation_enabled:
            shift_grid = shift_values
            shift_score_grid = np.array([cached_best_scale_at(t, 0.0)[1] for t in shift_values])

        rotation_grid_deg = rotation_score_grid = None
        if rotation_enabled:
            rotation_grid_deg = rotation_values_deg
            rotation_score_grid = np.array([cached_best_scale_at(0.0, d)[1] for d in rotation_values_rad])

        return RegistrationFit(
            scale=best_scale, anchor_shift_px=float(best_shift), rotation_offset_deg=float(np.degrees(best_dtheta)),
            score=best_score, homography=homography_for(best_scale, best_shift, best_dtheta),
            scale_grid=scale_grid, scale_score_grid=scale_score_grid,
            shift_grid=shift_grid, shift_score_grid=shift_score_grid,
            rotation_grid_deg=rotation_grid_deg, rotation_score_grid=rotation_score_grid,
        )
