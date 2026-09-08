"""Cannula-specific wiring for the keypoint-ray registration pipeline.

Each tool (cannula, forceps, ...) gets its own submodule here: the shared
framework at ``keypoint_registration``'s top level (segmentation, keypoint
extraction, tip definition, ray estimation, registration, visualization)
is fully generic, but which checkpoints to load and which hyperparameters
to use is genuinely tool-specific -- a forceps pipeline will want its own
``TipDefiner`` policy (bilateral tips, not one). This module IS the
validated cannula standard (notebook 40), fixed and non-configurable
except for case selection and the checkpoints/device to load: tip
definition, ray estimation, and scoring are not knobs here, they're facts
about how cannula registration works.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.training.models import TipJunctionHeatmapConvNeXtUNet

from ..keypoints import ImageKeypointExtractor, MaskKeypointExtractor
from ..pipeline import ToolKeypointRegistrationPipeline
from ..ray import MaskRadiusRayEstimator
from ..registration import TipAxisTverskyRegistrar
from ..segmentation import build_ensemble_segmenters
from ..tip_definition import CorrectedTipDefiner

TOOL_NAME = "cannula"
CF_RUN_ID = "tool_keypoints_02__cf"
OCT_RUN_ID = "mask_tip_keypoints_02__oct_tips_junction"
OCT_KEYPOINT_CHANNEL_NAMES = ("tip", "junction")
OCT_NATIVE_SHAPE = (128, 512)      # (height, width) -- matches the OCT tip model's own training shape
OCT_RESAMPLE_SHAPE = (512, 512)    # (height, width) -- matches notebook 34's skeleton-comparison convention

TIP_CORRECTION_RADIUS_PX = 2.0      # CorrectedTipDefiner.smoothing_radius_px, both branches
RAY_RADIUS_PX = 128.0                # MaskRadiusRayEstimator's neighborhood radius, both branches
ROTATION_RANGE_DEG = 5.0            # axis-derived rotation may wiggle +/- this many degrees
PRECISION_RECALL_BETA = 0.25        # precision weight is always (1 - PRECISION_RECALL_BETA); NOT the plain Tversky index
SCALE_SEARCH_BOUNDS = (0.1, 3.0)    # narrowed from TipAxisTverskyRegistrar's own (0.1, 30.0) default -- see its docstring


def build_pipeline(
    *, train_root: Path, roma_repository: Path | str = Path("external/romav2"),
    device: torch.device | None = None, provider_device: str = "auto",
    evaluate_against_ground_truth: bool = True,
) -> ToolKeypointRegistrationPipeline:
    """Assemble the validated cannula standard pipeline (notebook 40): the
    production ensemble segmenters, ``tool_keypoints_02__cf``'s image-input
    CF model, ``mask_tip_keypoints_02__oct_tips_junction``'s mask-input OCT
    model, ``CorrectedTipDefiner(smoothing_radius_px=2.0)`` tip resolution on
    both branches, the radius-based mask-PCA ray (128px neighborhood of raw
    mask pixels around the tip, no skeletonization -- skeleton-based
    estimators were tried and dropped, see ``ray.py``), axis alignment
    pinning rotation (allowed to wiggle +/-5deg) while the tip pins
    translation exactly, and precision/recall (beta=0.25) picking the free
    scale within ``(0.1, 3.0)`` (narrowed from the registrar's own class
    default -- see ``TipAxisTverskyRegistrar``'s docstring for why a wide
    bound is exploitable).

    None of this is parametrized here on purpose: this is what "the cannula
    pipeline" means, not one configuration among several. To try a genuine
    deviation (a different ``TipDefiner``, a different beta/scale bound,
    a different ``registration_freedom``), construct
    ``CorrectedTipDefiner``/``TipAxisTverskyRegistrar`` yourself and pass
    them into ``pipeline.finish(precomputed, cf_tip_definer=..., ...,
    registrar=...)`` -- overriding this pipeline's own defaults per call,
    same as every current benchmark/sweep script already does.
    """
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
    tip_definer = CorrectedTipDefiner(smoothing_radius_px=TIP_CORRECTION_RADIUS_PX)
    cf_ray = MaskRadiusRayEstimator(radius_px=RAY_RADIUS_PX)
    oct_ray = MaskRadiusRayEstimator(radius_px=RAY_RADIUS_PX)
    return ToolKeypointRegistrationPipeline(
        tool_name=TOOL_NAME,
        cf_segmenter=cf_segmenter, cf_keypoint_extractor=cf_keypoint_extractor,
        cf_tip_definer=tip_definer, cf_ray_estimator=cf_ray,
        oct_segmenter=oct_segmenter, oct_keypoint_extractor=oct_keypoint_extractor,
        oct_tip_definer=tip_definer, oct_ray_estimator=oct_ray,
        registrar=TipAxisTverskyRegistrar(
            tversky_alpha=1.0 - PRECISION_RECALL_BETA, tversky_beta=PRECISION_RECALL_BETA,
            anchor_slide_bound_px=0.0, rotation_range_deg=ROTATION_RANGE_DEG,
            scale_search_bounds=SCALE_SEARCH_BOUNDS,
        ),
        oct_resample_shape=OCT_RESAMPLE_SHAPE,
        evaluator=(
            FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20))
            if evaluate_against_ground_truth else None
        ),
    )
