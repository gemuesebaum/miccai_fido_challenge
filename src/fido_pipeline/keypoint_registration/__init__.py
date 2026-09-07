"""Parallel CF/OCT keypoint-and-skeleton-ray tool registration pipeline.

Each branch (CF, OCT) is: segmentation -> keypoint extraction -> tip
definition -> ray estimation, one pluggable object per step (see
``baseclass.py``). ``TipAxisTverskyRegistrar`` then combines both
branches' (mask, tip, ray) into one homography: axis alignment pins
rotation, the (optionally slightly slidable) tip pins translation, and a
Tversky score picks the one remaining free scale.

``ToolKeypointRegistrationPipeline.run(case)`` is the single entry point --
returns a ``PipelineResult`` holding every intermediate state (both
branches' masks/keypoints/tips/rays, the registration fit, the final
source-space homography, and a GT corner-error evaluation when available),
which ``visualization.py``'s functions turn into the plots notebook 40
built by hand. Meant to be run over many cases (a cannula test subset) to
compare deviations -- a different ``TipDefiner``, a different Tversky
alpha/beta, a different anchor-slide bound -- against this same baseline.
"""

from .baseclass import KeypointExtractor, RayEstimator, Registrar, TipDefiner, ToolSegmenter
from .gradient_refinement import GradientRefinementResult, GradientTverskyRefiner
from .hpo import CannulaRegistrationHPO, PrecomputedCaseCache
from .keypoints import ImageKeypointExtractor, MaskKeypointExtractor
from .pipeline import (
    PipelineFailure, PrecomputedCase, PrecomputedModality, ToolKeypointRegistrationPipeline,
    compose_source_homography,
)
from .ray import MaskRadiusRayEstimator, SkeletonRadiusRayEstimator, SkeletonWalkRayEstimator
from .registration import TipAxisTverskyRegistrar
from .results import KeypointResult, ModalityResult, PipelineResult, RayResult, RegistrationFit, TipResult
from .segmentation import EnsembleToolSegmenter, build_ensemble_segmenters
from .tip_definition import (
    CorrectedTipDefiner, HighestConfidenceTipDefiner, PassthroughTipDefiner, RayExtremeTipDefiner,
)

__all__ = [
    "ToolSegmenter", "KeypointExtractor", "TipDefiner", "RayEstimator", "Registrar",
    "EnsembleToolSegmenter", "build_ensemble_segmenters",
    "ImageKeypointExtractor", "MaskKeypointExtractor",
    "PassthroughTipDefiner", "RayExtremeTipDefiner", "HighestConfidenceTipDefiner", "CorrectedTipDefiner",
    "SkeletonWalkRayEstimator", "SkeletonRadiusRayEstimator", "MaskRadiusRayEstimator",
    "TipAxisTverskyRegistrar",
    "GradientTverskyRefiner", "GradientRefinementResult",
    "ToolKeypointRegistrationPipeline", "PipelineFailure", "compose_source_homography",
    "PrecomputedCase", "PrecomputedModality",
    "KeypointResult", "TipResult", "RayResult", "ModalityResult", "RegistrationFit", "PipelineResult",
    "CannulaRegistrationHPO", "PrecomputedCaseCache",
]
