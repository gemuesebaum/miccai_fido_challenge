"""Structured intermediate/output containers for the keypoint-ray registration pipeline.

Every step (segmentation, keypoint extraction, tip definition, ray
estimation, tip+axis+Tversky registration) is its own object producing one
of these -- so a full ``PipelineResult`` holds every intermediate state a
notebook needs to plot, not just the final homography, and running the
same pipeline over many cases never has to recompute anything by hand to
inspect a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fido_pipeline.evaluation import HomographyEvaluationResult


@dataclass(slots=True)
class KeypointResult:
    """Peak-extracted candidates per heatmap channel, from an ``ImageKeypointExtractor``/``MaskKeypointExtractor``."""

    heatmap: np.ndarray                       # (C, H, W) sigmoid'd
    presence: np.ndarray                      # (C,)
    channel_names: tuple[str, ...]
    candidates: dict[str, list[np.ndarray]]   # channel name -> [(x, y), ...], presence-gated

    def candidate_points(self, channel: str) -> list[np.ndarray]:
        return self.candidates.get(channel, [])


@dataclass(slots=True)
class TipResult:
    """One channel's defined tip point, or a recorded failure reason.

    ``source_candidate``/``source_channel`` keep whichever raw keypoint
    candidate a TipDefiner actually anchored on, even when it goes on to
    redefine ``point`` to something else entirely (e.g. ``RayExtremeTipDefiner``)
    -- useful for plotting "raw prediction vs. redefined tip" side by side.
    ``excluded_candidates`` records any OTHER raw candidates a multi-candidate
    resolution policy (e.g. ``HighestConfidenceTipDefiner``) rejected in
    favor of ``source_candidate`` -- so a plot can show exactly which
    prediction was chosen and which was passed over, not just the winner.
    """

    point: np.ndarray | None
    success: bool
    reason: str | None = None
    source_channel: str | None = None
    source_candidate: np.ndarray | None = None
    excluded_candidates: list[np.ndarray] = field(default_factory=list)


@dataclass(slots=True)
class RayResult:
    """A local direction estimate anchored at a tip, plus the skeleton it was read off of."""

    skeleton: np.ndarray       # (H, W) bool
    anchor: np.ndarray         # nearest skeleton pixel to the tip, (x, y)
    path: np.ndarray           # (N, 2) walked skeleton pixels, (x, y) per row
    direction: np.ndarray      # unit vector, (x, y)


@dataclass(slots=True)
class ModalityResult:
    """One modality's (CF or OCT) full segmentation -> keypoint -> tip -> ray chain.

    ``tool_mask``/``tip`` live in this modality's own "working" pixel space
    -- CF's native 1024x1024 for CF, the resampled+flipped 512x512 space
    (see ``pipeline.py``'s OCT branch) for OCT -- exactly what the ray
    estimator and the registrar both consume. ``diagnostics`` carries
    whatever else a given modality's branch needs downstream that doesn't
    fit the shared shape (e.g. OCT's native-orientation mask and its own
    resample scale, needed later only to compose the final source-space
    homography for GT comparison).
    """

    segmentation: Any                  # fido_pipeline.deployment.MaskPrediction
    tool_mask: np.ndarray               # (H, W) bool, working space
    keypoints: KeypointResult
    tip: TipResult
    ray: RayResult | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RegistrationFit:
    """The tip-pins-translation/axis-pins-rotation/Tversky-picks-(scale[,shift,rotation])
    result.

    ``scale_grid``/``scale_score_grid`` is the Tversky-vs-scale curve at
    shift=0/rotation-offset=0 (always computed, regardless of which of the
    two wiggle dimensions are enabled) -- notebook 34/40's original plot.
    ``shift_grid``/``shift_score_grid`` (None unless anchor sliding is
    enabled, ``anchor_slide_bound_px>0``) is the best-over-scale Tversky at
    each tried anchor shift, holding rotation offset at 0.
    ``rotation_grid_deg``/``rotation_score_grid`` (None unless rotation
    wiggle is enabled, ``rotation_range_deg>0``) is the same idea for the
    axis-rotation offset, holding anchor shift at 0. Both marginal curves
    are computed even when BOTH dimensions are enabled together (in which
    case the actual optimum, ``anchor_shift_px``/``rotation_offset_deg``,
    may differ from either marginal curve's own peak -- they're a diagnostic
    view of each dimension in isolation, not the joint optimization path).
    """

    scale: float
    anchor_shift_px: float
    rotation_offset_deg: float
    score: float
    homography: np.ndarray            # OCT working-space -> CF working-space
    scale_grid: np.ndarray
    scale_score_grid: np.ndarray
    shift_grid: np.ndarray | None = None
    shift_score_grid: np.ndarray | None = None
    rotation_grid_deg: np.ndarray | None = None
    rotation_score_grid: np.ndarray | None = None


@dataclass(slots=True)
class PipelineResult:
    """Everything one ``ToolKeypointRegistrationPipeline.run()`` call produced.

    Never left half-built on failure: ``cf``/``oct``/``fit`` are simply
    ``None`` and ``homography`` falls back to the pipeline's configured
    fallback -- mirrors ``FidoRegistrationPipeline.predict``'s own
    try/except convention, so a batch run over many cases never stops on
    one bad case.
    """

    case_id: str
    tool_name: str
    success: bool
    failure_reason: str | None
    cf: ModalityResult | None
    oct: ModalityResult | None
    fit: RegistrationFit | None
    homography: np.ndarray                                   # source-space, comparable to case.ground_truth
    ground_truth_evaluation: HomographyEvaluationResult | None
