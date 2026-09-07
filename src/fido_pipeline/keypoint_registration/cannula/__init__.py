"""Cannula-specific wiring for the keypoint-ray registration pipeline.

Each tool (cannula, forceps, ...) gets its own submodule here: the shared
framework at ``keypoint_registration``'s top level (segmentation, keypoint
extraction, tip definition, ray estimation, registration, visualization)
is fully generic, but which checkpoints to load and which hyperparameters
to use is genuinely tool-specific -- a forceps pipeline will want its own
``TipDefiner`` policy (bilateral tips, not one), and quite possibly
different ray-walk/Tversky/anchor-slide settings tuned for its own
geometry. This module is the validated cannula baseline (notebook 40)
packaged as one factory function, not a place for new generic logic.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.training.models import TipJunctionHeatmapConvNeXtUNet

from ..keypoints import ImageKeypointExtractor, MaskKeypointExtractor
from ..pipeline import ToolKeypointRegistrationPipeline
from ..ray import MaskRadiusRayEstimator, SkeletonRadiusRayEstimator, SkeletonWalkRayEstimator
from ..registration import TipAxisTverskyRegistrar
from ..segmentation import build_ensemble_segmenters
from ..tip_definition import HighestConfidenceTipDefiner

TOOL_NAME = "cannula"
CF_RUN_ID = "tool_keypoints_02__cf"
OCT_RUN_ID = "mask_tip_keypoints_02__oct_tips_junction"
OCT_KEYPOINT_CHANNEL_NAMES = ("tip", "junction")
OCT_NATIVE_SHAPE = (128, 512)      # (height, width) -- matches the OCT tip model's own training shape
OCT_RESAMPLE_SHAPE = (512, 512)    # (height, width) -- matches notebook 34's skeleton-comparison convention
TVERSKY_BETA = 0.0                  # tversky_alpha is always (1 - TVERSKY_BETA) -- one knob for the precision/recall balance
ANCHOR_SLIDE_BOUND_PX = 10.0
ROTATION_RANGE_DEG = 0.0            # 0 = off by default -- matches the already-validated baseline exactly

RAY_RADIUS_PX = 32.0                # used when RAY_ESTIMATOR is 'skeleton_radius' or 'mask_radius'
RAY_WALK_STEPS = 15                 # used when RAY_ESTIMATOR is 'skeleton_walk'

# 'skeleton_walk' | 'skeleton_radius' | 'mask_radius' -- same (mask, tip) -> RayResult
# interface either way (see ray.py), just a different point source for the direction fit.
RAY_ESTIMATOR_BUILDERS = {
    "skeleton_walk": lambda radius_px, max_steps: SkeletonWalkRayEstimator(max_steps=max_steps),
    "skeleton_radius": lambda radius_px, max_steps: SkeletonRadiusRayEstimator(radius_px=radius_px),
    "mask_radius": lambda radius_px, max_steps: MaskRadiusRayEstimator(radius_px=radius_px),
}


def _build_ray_estimator(name: str, *, radius_px: float, max_steps: int):
    try:
        builder = RAY_ESTIMATOR_BUILDERS[name]
    except KeyError:
        raise ValueError(f"ray_estimator must be one of {tuple(RAY_ESTIMATOR_BUILDERS)}") from None
    return builder(radius_px, max_steps)

# Categorical convenience over the two registrar knobs above -- "none" | "translation" |
# "rotation" | "both". A single integer for each range is interpreted as +/-that value,
# matching how ANCHOR_SLIDE_BOUND_PX already works.
REGISTRATION_FREEDOM_PRESETS = {
    "none": (0.0, 0.0),
    "translation": (ANCHOR_SLIDE_BOUND_PX, 0.0),
    "rotation": (0.0, ROTATION_RANGE_DEG if ROTATION_RANGE_DEG > 0 else 5.0),
    "both": (ANCHOR_SLIDE_BOUND_PX, ROTATION_RANGE_DEG if ROTATION_RANGE_DEG > 0 else 5.0),
}


def build_pipeline(
    *, train_root: Path, roma_repository: Path | str = Path("external/romav2"),
    device: torch.device | None = None, provider_device: str = "auto",
    evaluate_against_ground_truth: bool = True,
    registration_freedom: str = "translation",
    translation_range_px: float | None = None,
    rotation_range_deg: float | None = None,
    ray_estimator: str = "skeleton_radius",
    ray_radius_px: float | None = None,
    ray_walk_steps: int | None = None,
    tversky_beta: float | None = None,
    tversky_score_mode: str = "tversky",
) -> ToolKeypointRegistrationPipeline:
    """Assemble the validated cannula baseline pipeline (notebook 40): the
    production ensemble segmenters, ``tool_keypoints_02__cf``'s image-input
    CF model, ``mask_tip_keypoints_02__oct_tips_junction``'s mask-input OCT
    model, highest-confidence tip resolution (a cannula has exactly one
    physical tip, so a second candidate is resolved by raw heatmap
    confidence rather than failing outright), the radius-based skeleton
    ray (robust to a small skeleton disruption right near the tip, unlike
    a step-count walk), and the tip+axis+Tversky registrar -- every value
    here is a plain module constant above, not buried in this function, so
    a deviation is "import this module, override one constant, call
    ``build_pipeline`` again" rather than a rewrite.
    ``PassthroughTipDefiner``/``SkeletonWalkRayEstimator``
    (``keypoint_registration``'s top level) remain available as the
    stricter/older alternatives to compare against.

    ``registration_freedom`` is the master switch for which of the two
    "pinned" registration constraints are allowed to relax at all --
    ``"none"`` (exact tip-pin, exact axis rotation -- notebook 34's original),
    ``"translation"`` (the tip may slide along its own ray -- the validated
    default), ``"rotation"`` (the axis-derived rotation may rotate a bit),
    or ``"both"`` (jointly searched -- substantially more expensive, see
    ``TipAxisTverskyRegistrar``'s own docstring on the (scale, shift, dtheta)
    grid cost). ``translation_range_px``/``rotation_range_deg``, when given,
    only change the MAGNITUDE of whichever dimension(s) ``registration_freedom``
    already turned on -- e.g. passing ``rotation_range_deg=5`` while
    ``registration_freedom='translation'`` does NOT enable rotation
    wiggle, it's simply ignored, so picking a category is always
    sufficient on its own to control cost (translation-only never
    silently becomes the far more expensive joint grid search). A single
    number is interpreted as +/-that value, exactly like
    ``ANCHOR_SLIDE_BOUND_PX`` already works.

    ``ray_estimator`` picks which of the three ``RayEstimator`` variants
    (``ray.py``) both branches use -- ``'skeleton_walk'``, ``'skeleton_radius'``
    (the validated default), or ``'mask_radius'`` (reads the raw mask
    instead of a skeleton, sidestepping skeleton-manufactured forks).
    ``ray_radius_px``/``ray_walk_steps`` override ``RAY_RADIUS_PX``/
    ``RAY_WALK_STEPS`` when given; only the one relevant to the chosen
    ``ray_estimator`` is actually used. Same estimator/radius is used for
    both CF and OCT -- pass different `EnsembleToolSegmenter`/etc. objects
    directly to `ToolKeypointRegistrationPipeline` yourself if you want the
    two modalities to differ.

    ``tversky_beta`` is the single knob for the registrar's precision/recall
    balance -- ``tversky_alpha`` is always ``1 - tversky_beta``, not a
    separate parameter. ``beta=0`` (the default) is pure precision: nothing
    penalizes the warped OCT mask failing to cover real CF-tool area, which
    is exactly what lets scale refinement degenerate into shrinking the
    mask down to nothing (less warped area -> mechanically less false-
    positive spillover, for free, since missed coverage isn't penalized at
    all). Raising it -- e.g. 0.2-0.5, with 0.5 giving the standard balanced
    Dice score -- makes that shrinkage costly instead of free.

    ``tversky_score_mode`` ('tversky' default, or 'precision_recall') picks
    between ``TipAxisTverskyRegistrar``'s two scoring formulas -- see that
    class's own docstring. Matters when CF's and OCT's tool masks have very
    different absolute extents (e.g. CF genuinely shows more of the same
    tool): plain 'tversky' shares one denominator across raw pixel counts,
    so the larger mask's own size can dominate the score regardless of
    tversky_beta; 'precision_recall' normalizes precision and recall by
    each mask's OWN extent first, so a size asymmetry can't dominate.
    """
    if registration_freedom not in REGISTRATION_FREEDOM_PRESETS:
        raise ValueError(f"registration_freedom must be one of {tuple(REGISTRATION_FREEDOM_PRESETS)}")
    preset_translation, preset_rotation = REGISTRATION_FREEDOM_PRESETS[registration_freedom]
    translation_is_active = registration_freedom in ("translation", "both")
    rotation_is_active = registration_freedom in ("rotation", "both")
    translation_bound = (
        (translation_range_px if translation_range_px is not None else preset_translation)
        if translation_is_active else 0.0
    )
    rotation_bound = (
        (rotation_range_deg if rotation_range_deg is not None else preset_rotation)
        if rotation_is_active else 0.0
    )
    resolved_radius_px = ray_radius_px if ray_radius_px is not None else RAY_RADIUS_PX
    resolved_walk_steps = ray_walk_steps if ray_walk_steps is not None else RAY_WALK_STEPS
    resolved_beta = tversky_beta if tversky_beta is not None else TVERSKY_BETA
    resolved_alpha = 1.0 - resolved_beta

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_root = Path(train_root)

    cf_segmenter, oct_segmenter = build_ensemble_segmenters(
        train_root=train_root, cf_output_shape=(1024, 1024), oct_output_shape=OCT_NATIVE_SHAPE,
        roma_repository=roma_repository, device=provider_device,
    )
    cf_keypoint_extractor = ImageKeypointExtractor.build(
        train_root / CF_RUN_ID, TipJunctionHeatmapConvNeXtUNet, device,
    )
    oct_keypoint_extractor = MaskKeypointExtractor.build(
        train_root / OCT_RUN_ID, TipJunctionHeatmapConvNeXtUNet, device,
        channel_names=OCT_KEYPOINT_CHANNEL_NAMES,
    )
    cf_ray = _build_ray_estimator(ray_estimator, radius_px=resolved_radius_px, max_steps=resolved_walk_steps)
    oct_ray = _build_ray_estimator(ray_estimator, radius_px=resolved_radius_px, max_steps=resolved_walk_steps)
    return ToolKeypointRegistrationPipeline(
        tool_name=TOOL_NAME,
        cf_segmenter=cf_segmenter, cf_keypoint_extractor=cf_keypoint_extractor,
        cf_tip_definer=HighestConfidenceTipDefiner(), cf_ray_estimator=cf_ray,
        oct_segmenter=oct_segmenter, oct_keypoint_extractor=oct_keypoint_extractor,
        oct_tip_definer=HighestConfidenceTipDefiner(), oct_ray_estimator=oct_ray,
        registrar=TipAxisTverskyRegistrar(
            tversky_alpha=resolved_alpha, tversky_beta=resolved_beta, score_mode=tversky_score_mode,
            anchor_slide_bound_px=translation_bound, rotation_range_deg=rotation_bound,
        ),
        oct_resample_shape=OCT_RESAMPLE_SHAPE,
        evaluator=(
            FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20))
            if evaluate_against_ground_truth else None
        ),
    )
