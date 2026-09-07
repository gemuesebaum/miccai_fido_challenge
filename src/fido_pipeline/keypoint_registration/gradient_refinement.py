"""Optional continuous local refinement of a grid-search ``RegistrationFit``,
via gradient descent on a SOFT (probability-based) Tversky objective.

The grid search's own Tversky objective (thresholded BOOLEAN masks, warped
with nearest-neighbor interpolation) is piecewise-constant in (scale,
shift, rotation): nudging a continuous parameter by a tiny amount almost
never changes which discrete source pixel a nearest-neighbor warp samples,
so the score doesn't change either -- zero gradient almost everywhere,
with sudden jumps only at isolated parameter values where a pixel's
sampled location crosses a source-pixel boundary. A gradient-based
optimizer dropped onto that objective has no usable signal.

This instead warps the raw sigmoid PROBABILITY maps (not thresholded
booleans) with BILINEAR interpolation (continuous, not a step function)
and computes Tversky with soft sums instead of boolean counts -- exactly
the differentiable Tversky *loss* already standard for training
segmentation networks, applied here at inference time instead. Every
warp/score computation is built as a PyTorch autograd graph, so the
gradients used are analytic (via ``torch.linalg.inv`` and
``F.grid_sample``, both differentiable), not a finite-difference
approximation on a function that doesn't actually vary smoothly.

Deliberately a fully separate module: nothing in ``registration.py``,
``results.py``, ``ray.py``, or ``tip_definition.py`` is touched by this at
all. This only ever CONSUMES an already-computed ``RegistrationFit`` and
refines a further (dx, dy, dtheta, scale factor) on top of it -- not
calling this at all reproduces the grid-search-only behavior exactly,
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .results import ModalityResult, RegistrationFit


def _similarity_matrix(
    cf_tip: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor, dtheta: torch.Tensor, dscale: torch.Tensor,
) -> torch.Tensor:
    """``T(cf_tip + [dx, dy]) @ R(dtheta) @ S(dscale) @ T(-cf_tip)``, as a 3x3
    homogeneous matrix -- scales by ``dscale`` and rotates by ``dtheta``
    around ``cf_tip``, then translates by ``(dx, dy)``. At
    ``dx=dy=dtheta=0, dscale=1`` this is the identity, so composing it with
    the grid search's own homography reproduces that homography exactly."""
    cos_t, sin_t = torch.cos(dtheta), torch.sin(dtheta)
    r00, r01 = dscale * cos_t, -dscale * sin_t
    r10, r11 = dscale * sin_t, dscale * cos_t
    tx = cf_tip[0] + dx - (r00 * cf_tip[0] + r01 * cf_tip[1])
    ty = cf_tip[1] + dy - (r10 * cf_tip[0] + r11 * cf_tip[1])
    zero = torch.zeros((), dtype=dtheta.dtype, device=dtheta.device)
    one = torch.ones((), dtype=dtheta.dtype, device=dtheta.device)
    row0 = torch.stack([r00, r01, tx])
    row1 = torch.stack([r10, r11, ty])
    row2 = torch.stack([zero, zero, one])
    return torch.stack([row0, row1, row2])


@dataclass(slots=True)
class GradientRefinementResult:
    """A ``GradientTverskyRefiner``'s output -- a further (dx, dy, dtheta,
    scale factor) applied on top of an existing, UNCHANGED grid-search
    ``RegistrationFit`` (kept as ``base_fit`` so falling back to
    grid-search-only is just "use ``base_fit.homography`` instead of
    ``homography``", nothing to undo)."""

    homography: np.ndarray    # OCT working-space -> CF working-space, refined
    score: float              # soft-Tversky score at the refined parameters (NOT comparable to base_fit.score -- different objective)
    dx_px: float
    dy_px: float
    dtheta_deg: float
    scale_factor: float        # multiplicative -- refined_scale = base_fit.scale * scale_factor; 1.0 when scale refinement is disabled
    base_fit: RegistrationFit


@dataclass(slots=True)
class GradientTverskyRefiner:
    """Continuous local refinement of a ``RegistrationFit``'s homography via
    gradient descent on a soft (probability-based, bilinearly-warped)
    Tversky objective -- see this module's own docstring for why the grid
    search's own (boolean, nearest-neighbor) objective can't be reused for
    this directly.

    Bounded to stay within a trust region around the grid-search answer:
    translation freely in 2D (NOT constrained to slide along the ray, unlike
    the grid search's own anchor slide) within ``translation_radius_px`` of
    the CF tip, rotation within +/-``rotation_range_deg`` of the grid
    search's own rotation, and scale within a factor of
    ``(1 +/- scale_range_ratio)`` of the grid search's own scale
    (``scale_range_ratio=0`` disables scale refinement entirely -- same
    "0 disables this dimension" convention as everywhere else in this
    package, not a special case). Scale is parametrized in LOG space
    (``dscale = exp(log_scale_delta)``, clamped symmetrically in log-space)
    rather than linearly, since scale is a multiplicative quantity -- the
    same reason the grid search itself uses ``np.geomspace``, not a linear
    grid, to sweep it.

    Requires ``'tool_probability'`` in both ``ModalityResult.diagnostics``
    (see ``pipeline.py``'s ``_run_cf``/``_run_oct``) -- raises if missing
    rather than silently falling back to something else.

    ``score_mode='tversky'`` (default): the standard soft-Tversky objective
    described above. ``score_mode='precision_recall'``: ``tversky_alpha*precision
    + tversky_beta*recall`` with soft precision/recall each normalized by
    their OWN mask's (soft) extent -- see ``TipAxisTverskyRegistrar``'s
    identical option for why this matters when the two masks have very
    different absolute sizes. Same ``tversky_alpha``/``tversky_beta``
    fields either way, just reinterpreted as precision/recall weights.
    """

    translation_radius_px: float = 15.0
    rotation_range_deg: float = 5.0
    scale_range_ratio: float = 0.0
    steps: int = 200
    learning_rate: float = 1.0
    tversky_alpha: float = 1.0
    tversky_beta: float = 0.0
    score_mode: str = "tversky"  # 'tversky' | 'precision_recall'

    def refine(self, fit: RegistrationFit, cf: ModalityResult, oct_: ModalityResult) -> GradientRefinementResult:
        if self.score_mode not in ("tversky", "precision_recall"):
            raise ValueError("score_mode must be 'tversky' or 'precision_recall'")
        cf_probability = cf.diagnostics.get("tool_probability")
        oct_probability = oct_.diagnostics.get("tool_probability")
        if cf_probability is None or oct_probability is None:
            raise ValueError(
                "GradientTverskyRefiner needs 'tool_probability' in both ModalityResult.diagnostics -- "
                "only present when the pipeline that produced them stores it (see pipeline.py's "
                "_run_cf/_run_oct)."
            )

        dtype = torch.float32
        base_homography = torch.tensor(fit.homography, dtype=dtype)
        cf_tip = torch.tensor(np.ascontiguousarray(cf.tip.point), dtype=dtype)
        # np.ascontiguousarray: OCT's tool_probability comes from np.fliplr(...)
        # (pipeline.py's _run_oct), a negative-stride VIEW torch.tensor can't
        # accept directly -- CF's never needs this, but applying it
        # unconditionally to both is simpler than special-casing which one.
        fixed_probability = torch.tensor(np.ascontiguousarray(cf_probability), dtype=dtype)
        moving_probability = torch.tensor(np.ascontiguousarray(oct_probability), dtype=dtype)
        target_height, target_width = cf_probability.shape
        source_height, source_width = oct_probability.shape
        rotation_bound = float(np.radians(self.rotation_range_deg))
        log_scale_bound = float(np.log1p(self.scale_range_ratio))  # 0 when scale_range_ratio=0 -> dscale pinned to 1.0

        dx = torch.zeros((), dtype=dtype, requires_grad=True)
        dy = torch.zeros((), dtype=dtype, requires_grad=True)
        dtheta = torch.zeros((), dtype=dtype, requires_grad=True)
        log_dscale = torch.zeros((), dtype=dtype, requires_grad=True)
        optimizer = torch.optim.Adam([dx, dy, dtheta, log_dscale], lr=self.learning_rate)

        ys, xs = torch.meshgrid(
            torch.arange(target_height, dtype=dtype), torch.arange(target_width, dtype=dtype), indexing="ij",
        )
        target_coords = torch.stack([xs, ys, torch.ones_like(xs)], dim=0).reshape(3, -1)

        best_score = -float("inf")
        best_params = (0.0, 0.0, 0.0, 0.0)

        for _ in range(self.steps):
            optimizer.zero_grad()
            dscale = torch.exp(log_dscale)
            extra = _similarity_matrix(cf_tip, dx, dy, dtheta, dscale)
            homography = extra @ base_homography
            source_from_target = torch.linalg.inv(homography) @ target_coords
            source_from_target = source_from_target / source_from_target[2:3]
            source_x = source_from_target[0].reshape(target_height, target_width)
            source_y = source_from_target[1].reshape(target_height, target_width)
            # grid_sample's align_corners=False normalized-coordinate convention:
            # pixel index i -> ((i + 0.5) / size) * 2 - 1.
            grid_x = (source_x + 0.5) / source_width * 2 - 1
            grid_y = (source_y + 0.5) / source_height * 2 - 1
            grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
            warped = F.grid_sample(
                moving_probability[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False,
            )[0, 0]

            true_positive = (warped * fixed_probability).sum()
            false_positive = (warped * (1 - fixed_probability)).sum()
            false_negative = ((1 - warped) * fixed_probability).sum()
            if self.score_mode == "precision_recall":
                precision = true_positive / (true_positive + false_positive + 1e-8)
                recall = true_positive / (true_positive + false_negative + 1e-8)
                score = self.tversky_alpha * precision + self.tversky_beta * recall
            else:
                denominator = true_positive + self.tversky_alpha * false_positive + self.tversky_beta * false_negative
                score = true_positive / (denominator + 1e-8)
            (-score).backward()
            optimizer.step()

            # Projected gradient descent: re-clamp the actual parameters after
            # each step (not just a clamped copy used in the forward pass) so a
            # parameter that overshoots the bound doesn't get stuck there with
            # a permanently zeroed gradient.
            with torch.no_grad():
                dx.clamp_(-self.translation_radius_px, self.translation_radius_px)
                dy.clamp_(-self.translation_radius_px, self.translation_radius_px)
                dtheta.clamp_(-rotation_bound, rotation_bound)
                log_dscale.clamp_(-log_scale_bound, log_scale_bound)

            current_score = float(score.detach())
            if current_score > best_score:
                best_score = current_score
                best_params = (
                    float(dx.detach()), float(dy.detach()), float(dtheta.detach()), float(log_dscale.detach()),
                )

        best_dx, best_dy, best_dtheta, best_log_dscale = best_params
        best_dscale = float(np.exp(best_log_dscale))
        with torch.no_grad():
            refined = _similarity_matrix(
                cf_tip, torch.tensor(best_dx, dtype=dtype), torch.tensor(best_dy, dtype=dtype),
                torch.tensor(best_dtheta, dtype=dtype), torch.tensor(best_dscale, dtype=dtype),
            ) @ base_homography
        refined_homography = refined.numpy().astype(np.float64)
        refined_homography = refined_homography / refined_homography[2, 2]

        return GradientRefinementResult(
            homography=refined_homography, score=best_score,
            dx_px=best_dx, dy_px=best_dy, dtheta_deg=float(np.degrees(best_dtheta)), scale_factor=best_dscale,
            base_fit=fit,
        )
