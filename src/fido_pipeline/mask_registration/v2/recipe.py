"""V2 pipeline: recipe dataclass + assembly + top-level orchestrator.

Reuses v1 wholesale wherever v1 is unchanged (``tool_guided_vessel``,
``vessel_primary``, the RoMa matcher/representation/augmentation objects,
``RuleBasedMaskRegistrationPipeline``/``VesselFirstRegistrationPolicy``
themselves) and adds only what's actually new: the preprocessing chain
(``v2.preprocessing``), the tool_only dispatcher (``v2.tool_only``), and the
unified last-resort fallback (``v2.branches.GenericFallbackBranch``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from fido_pipeline.data.models import FidoCase
from fido_pipeline.deployment import (
    FidoPipelineResult, PRODUCTION_CHECKPOINT, PRODUCTION_RUN_ID, PRODUCTION_THRESHOLD,
    production_pipeline_recipe,
)
from fido_pipeline.keypoint_registration import CorrectedTipDefiner, cannula
from fido_pipeline.mask_registration import MaskPair
from fido_pipeline.mask_registration.adaptive import RuleBasedMaskRegistrationPipeline, VesselFirstRegistrationPolicy

from .branches import GenericFallbackBranch, ToolOnlyBranchV2
from .preprocessing import (
    ABSOLUTE_FLOOR_PX, DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT, RELATIVE_FRACTION,
    EndoilluminatorRemovalProcessor, PerClassBilateralPresenceProcessor, UnifiedObjectConsistencyProcessor,
)
from .tool_only import (
    CannulaKeypointRayToolOnlyStrategy, CannulaPCABoundaryToolOnlyStrategy,
    RomaSimilarityToolOnlyStrategy, ToolOnlyDispatchPipeline,
)

CLASS_NAMES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")


@dataclass(slots=True)
class PipelineRecipeV2:
    """The tunable knobs -- mirrors notebook 25's own "every parameter
    visible" cell, but for v2. Most of these are fixed at their validated
    values; the ones actually worth touching in a trial are called out per
    field.
    """

    train_root: Path
    roma_repository: Path = Path("external/romav2")
    device: str = "auto"

    # === Segmentation ensemble identity ===
    run_id: str = PRODUCTION_RUN_ID
    checkpoint: str = PRODUCTION_CHECKPOINT
    threshold: float = PRODUCTION_THRESHOLD

    # === Stage 1: endoilluminator removal ===
    remove_endoilluminator: bool = True

    # === Stage 2: unified tool/ILM object consistency ===
    object_consistency_dilation_radius_px: int = 8
    object_consistency_minimum_component_pixels: int = 8
    keep_largest_component: bool = True  # the v1->v2 behavior change; False restores v1's own default

    # === Stage 3: per-class bilateral presence threshold ===
    # See preprocessing.py's own docstring for why this can't be a flat
    # value -- max(absolute_floor_px, relative_fraction * class's own GT
    # median-when-present size). relative_fraction is the one most worth
    # sweeping in a trial; 0.05 is a starting point, not a validated number.
    presence_absolute_floor_px: int = ABSOLUTE_FLOOR_PX
    presence_relative_fraction: float = RELATIVE_FRACTION
    median_pixels_when_present: dict = field(default_factory=lambda: DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT)

    # === tool_only: dedicated cannula strategy (either beats plain
    # RoMa/similarity on the full 472-case cannula population) ===
    enable_cannula_keypoint_ray: bool = True
    # "keypoint_ray": tip-detection model + skeleton-ray axis (this
    # session's originally validated result, +0.066 mean AUC over plain
    # RoMa/similarity). "pca_boundary": no tip-detection model at all --
    # segmentation-only PCA axis + boundary heuristic + radius-bounded
    # refinement (notebook 44's exploration, promoted to
    # keypoint_registration.pca_boundary). Both remain independently
    # buildable/packageable -- this only selects which one THIS recipe uses.
    cannula_tool_only_method: str = "keypoint_ray"
    cannula_cf_run_id: str = cannula.CF_RUN_ID
    cannula_oct_run_id: str = cannula.OCT_RUN_ID
    cannula_tip_correction_radius_px: float = 2.0
    cannula_rotation_range_deg: float = 5.0
    # Precision/recall weighted score (NOT the plain Tversky index -- see
    # TipAxisTverskyRegistrar's own docstring, which no longer computes
    # plain Tversky at all); beta weights recall, 1-beta weights precision.
    cannula_precision_recall_beta: float = 0.25
    # Closes the unbounded-scale-search degenerate mode found this session
    # (blow the OCT mask up until it coincidentally covers enough of CF to
    # score well, at 500+ px actual error) -- see TipAxisTverskyRegistrar's
    # own class default (0.1, 30.0) vs this validated bound.
    cannula_scale_search_bounds: tuple[float, float] = (0.1, 3.0)

    refine_tool_only: str = "never"
    verbose: bool = True


def _build_preprocessing_chain(recipe: PipelineRecipeV2):
    from fido_pipeline.mask_registration.preprocessing import MaskProcessorChain

    return MaskProcessorChain([
        EndoilluminatorRemovalProcessor(enabled=recipe.remove_endoilluminator),
        UnifiedObjectConsistencyProcessor(
            discovery_dilation_radius_px=recipe.object_consistency_dilation_radius_px,
            minimum_component_pixels=recipe.object_consistency_minimum_component_pixels,
            keep_largest_component=recipe.keep_largest_component,
            foreground_threshold=recipe.threshold,
        ),
        PerClassBilateralPresenceProcessor(
            threshold=recipe.threshold,
            absolute_floor_px=recipe.presence_absolute_floor_px,
            relative_fraction=recipe.presence_relative_fraction,
            median_pixels_when_present=recipe.median_pixels_when_present,
        ),
    ])


def _build_cannula_keypoint_pipeline(recipe: PipelineRecipeV2):
    # cannula.build_pipeline() no longer takes registration/scoring
    # overrides at all -- it always assembles the fixed cannula standard
    # (precision/recall beta=0.25, rotation freedom +/-5deg, tip correction
    # 2.0px, scale bounds (0.1, 3.0)). v2 still wants these as its OWN
    # tunable recipe fields, so mutate the built pipeline in place instead
    # of passing overrides through build_pipeline (same pattern already
    # used throughout this session's benchmarking scripts, e.g. the shared
    # ClassAwareDiceRefiner patch).
    pipeline = cannula.build_pipeline(
        train_root=recipe.train_root, roma_repository=recipe.roma_repository, provider_device=recipe.device,
        evaluate_against_ground_truth=False,
    )
    tip_definer = CorrectedTipDefiner(smoothing_radius_px=recipe.cannula_tip_correction_radius_px)
    pipeline.cf_tip_definer = tip_definer
    pipeline.oct_tip_definer = tip_definer
    pipeline.registrar.rotation_range_deg = recipe.cannula_rotation_range_deg
    pipeline.registrar.tversky_alpha = 1.0 - recipe.cannula_precision_recall_beta
    pipeline.registrar.tversky_beta = recipe.cannula_precision_recall_beta
    pipeline.registrar.scale_search_bounds = recipe.cannula_scale_search_bounds
    return pipeline


def _build_cannula_pca_boundary_pipeline(recipe: PipelineRecipeV2):
    """No tip-detection model at all -- segmentation-only PCA axis +
    boundary heuristic + radius-bounded refinement (notebook 44's
    exploration, promoted to ``keypoint_registration.pca_boundary``).
    Coexists with ``_build_cannula_keypoint_pipeline`` above; selected via
    ``recipe.cannula_tool_only_method``."""
    from fido_pipeline.keypoint_registration import pca_boundary

    return pca_boundary.build_pipeline(
        train_root=recipe.train_root, roma_repository=recipe.roma_repository, provider_device=recipe.device,
        evaluate_against_ground_truth=False,
    )


def build_registration_pipeline_v2(recipe: PipelineRecipeV2) -> "V2RegistrationPipeline":
    """Assemble the complete v2 pipeline: reuse v1's providers/tool_guided_vessel/
    vessel_primary verbatim, add the new preprocessing chain, the tool_only
    dispatcher, and the unified fallback branch."""
    v1_recipe = production_pipeline_recipe(
        train_root=recipe.train_root, roma_repository=recipe.roma_repository, device=recipe.device,
        run_id=recipe.run_id, checkpoint=recipe.checkpoint, threshold=recipe.threshold,
        name="v2_pipeline",
    )
    # v2 does its OWN, unified tool/ILM consistency at the MaskPair level
    # (UnifiedObjectConsistencyProcessor) -- disable v1's per-modality,
    # pre-fusion version (radius 8px, no ILM coverage) so it isn't applied
    # twice with two different, inconsistent parameterizations.
    v1_recipe.postprocessing = "passthrough"
    fundus_provider, oct_provider = v1_recipe.build_providers()

    tool_guided_vessel = v1_recipe.tool_guided_vessel
    vessel_primary = v1_recipe.vessel_primary
    tool_only_v1_pipeline = v1_recipe.tool_only.pipeline

    # Reuses vessel_primary's own already-built uncropped RoMa provider +
    # mask processor (loading RoMa v2 once, not twice) -- only the
    # estimator/refiner differ, matching tool_only's own rationale for a
    # similarity-only fit on an uncropped, unanchored correspondence set.
    from fido_pipeline.mask_registration.pipeline import MaskRegistrationPipeline
    from fido_pipeline.mask_registration.refinement import NoRefinement
    from fido_pipeline.registration import SimilarityHomographyEstimator

    fallback_recipe = replace(
        vessel_primary.pipeline.recipe,
        name="generic_fallback",
        homography_estimator=SimilarityHomographyEstimator(
            reprojection_threshold=5.0, confidence=0.999, max_iterations=10_000,
        ),
        refiner=NoRefinement(),
    )
    generic_fallback_branch = GenericFallbackBranch(
        MaskRegistrationPipeline(fallback_recipe), class_names=CLASS_NAMES,
    )

    roma_similarity_strategy = RomaSimilarityToolOnlyStrategy(tool_only_v1_pipeline)
    strategies = {}
    if recipe.enable_cannula_keypoint_ray:
        if recipe.cannula_tool_only_method == "keypoint_ray":
            strategies["cannula"] = CannulaKeypointRayToolOnlyStrategy(
                keypoint_pipeline=_build_cannula_keypoint_pipeline(recipe),
                fallback=roma_similarity_strategy,
            )
        elif recipe.cannula_tool_only_method == "pca_boundary":
            strategies["cannula"] = CannulaPCABoundaryToolOnlyStrategy(
                pca_pipeline=_build_cannula_pca_boundary_pipeline(recipe),
                fallback=roma_similarity_strategy,
            )
        else:
            raise ValueError(f"unknown cannula_tool_only_method: {recipe.cannula_tool_only_method!r}")
    tool_only_dispatch = ToolOnlyDispatchPipeline(strategies=strategies, default=roma_similarity_strategy)
    tool_only_branch = ToolOnlyBranchV2(tool_only_dispatch)

    registration_pipeline = RuleBasedMaskRegistrationPipeline(
        VesselFirstRegistrationPolicy((
            tool_guided_vessel, vessel_primary, tool_only_branch, generic_fallback_branch,
        )),
        refine_tool_only=recipe.refine_tool_only,
        follow_up_refiner=None,
        verbose=recipe.verbose,
    )
    preprocessing = _build_preprocessing_chain(recipe)
    return V2RegistrationPipeline(
        fundus_mask_provider=fundus_provider, oct_mask_provider=oct_provider,
        preprocessing=preprocessing, registration_pipeline=registration_pipeline,
        tool_only_dispatch=tool_only_dispatch,
    )


@dataclass(slots=True)
class V2RegistrationPipeline:
    """Same ``predict(oct_volume, fundus_image) -> FidoPipelineResult``
    contract as ``FidoRegistrationPipeline`` (drop-in for
    ``ChallengePipelineBenchmarkRunner`` and everything else built around
    that interface this session), with the new preprocessing chain inserted
    between mask fusion and evidence analysis, and the raw case threaded to
    ``tool_only_dispatch`` for the one branch that needs it.
    """

    fundus_mask_provider: object
    oct_mask_provider: object
    preprocessing: object
    registration_pipeline: RuleBasedMaskRegistrationPipeline
    tool_only_dispatch: ToolOnlyDispatchPipeline
    fallback_homography: np.ndarray = field(default_factory=lambda: np.eye(3))

    def predict(self, oct_volume: np.ndarray, fundus_image: np.ndarray) -> FidoPipelineResult:
        from time import perf_counter

        started = perf_counter()
        try:
            fundus = self.fundus_mask_provider.provide(fundus_image)
            oct_prediction = self.oct_mask_provider.provide(oct_volume)
            if fundus.class_names != oct_prediction.class_names:
                raise ValueError("mask providers must emit the same ordered classes")
            pair = MaskPair(
                fixed=fundus.mask.astype(np.float32), moving=oct_prediction.mask.astype(np.float32),
                class_names=fundus.class_names,
                metadata={
                    "fixed_source_to_mask": fundus.source_to_mask,
                    "moving_source_to_mask": oct_prediction.source_to_mask,
                },
            )
            pair = self.preprocessing.process(pair)
            self.tool_only_dispatch.set_case(
                FidoCase(case_id="v2_predict", oct_volume=oct_volume, microscope_image=fundus_image)
            )
            registration = self.registration_pipeline.register(pair)
            mask_h = registration.homography
            homography = np.linalg.inv(fundus.source_to_mask) @ mask_h @ oct_prediction.source_to_mask
            homography = homography / homography[2, 2]
            success = bool(registration.success)
            diagnostics = {"registration_method": registration.method}
        except Exception as error:  # noqa: BLE001 -- one bad case must not raise past predict()
            homography = self.fallback_homography.copy()
            success = False
            fundus = oct_prediction = registration = None
            diagnostics = {"failure_reason": f"{type(error).__name__}: {error}"}
        return FidoPipelineResult(
            homography=homography, success=success, runtime_ms=(perf_counter() - started) * 1000,
            fundus_mask=fundus, oct_mask=oct_prediction, registration=registration, diagnostics=diagnostics,
        )
