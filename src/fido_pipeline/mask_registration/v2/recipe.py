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
from typing import Mapping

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
    ensemble_split_count: int = 3

    # === Stage 1: endoilluminator removal ===
    # Defaults to KEEPING the endoilluminator (not removing it bilaterally) --
    # flag-controlled so a specific recipe/trial can still opt into removing
    # it, but that is no longer the standard behavior.
    remove_endoilluminator: bool = False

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

    # === RoMa correspondence representation, for tool_guided_vessel/
    # vessel_primary/the RoMa-similarity tool_only fallback/generic_fallback
    # (whichever of these still call RoMa at all) ===
    # "color": SemanticColorRepresentation (v1's own default -- each active
    # class rendered in its own fixed color). "binary": BinaryUnionRepresentation
    # (every active class unioned into one plain binary foreground mask, no
    # per-class identity) -- validated this session to fix a numerical
    # instability in tool_guided_vessel's Dice refinement (occasional
    # exploded homographies) without hurting, and mildly helping, overall
    # AUC. SemanticEndpointEvidenceFilter's same-class check reads the
    # ORIGINAL per-class mask tensor, never the rendered representation, so
    # this only changes what RoMa itself sees for matching.
    roma_representation: str = "color"

    # Overrides the shared ClassAwareDiceRefiner's class_weights (v1's own
    # default: {"vessels": 7.32, "forceps": 1.0, "endoilluminator": 0.5,
    # "cannula": 0.5}, ILM implicitly 1.0). None leaves v1's default
    # untouched. Validated this session: {"vessels": 10.0, "ilm": 1.0,
    # "forceps": 1.0, "endoilluminator": 1.0, "cannula": 1.0} (a plain 10:1
    # vessel:everything-else ratio) outperformed both v1's own weights and
    # an all-zero-except-vessels weighting, on the full 1214-case population
    # with roma_representation="binary".
    dice_class_weights: Mapping[str, float] | None = None

    # When True, strips the gradient-based Dice refinement stage entirely
    # from tool_guided_vessel/vessel_primary/generic_fallback, leaving
    # RoMa's own RANSAC-fit homography/similarity transform as the final
    # answer ("RoMa-only" registration -- no per-case pixel-level
    # refinement pass at all). tool_only never had this refinement anyway
    # (refine_tool_only="never"/follow_up_refiner=None), so this only
    # changes the three branches that otherwise call ClassAwareDiceRefiner.
    disable_dice_refinement: bool = False

    # === tool_only: dedicated cannula strategy (either beats plain
    # RoMa/similarity on the full 472-case cannula population) ===
    enable_cannula_keypoint_ray: bool = True
    # "keypoint_ray": tip-detection model + skeleton-ray axis (this
    # session's originally validated result, +0.066 mean AUC over plain
    # RoMa/similarity). "pca_boundary": no tip-detection model at all --
    # segmentation-only PCA axis + boundary heuristic + radius-bounded
    # refinement (notebook 44's exploration, promoted to
    # keypoint_registration.pca_boundary). "keypoint_ray_then_pca_boundary":
    # try tip-detection first, fall back to the PCA-boundary method (which
    # only fails on a degenerate/empty mask -- rare) when tip detection
    # itself fails, and only fall back to plain RoMa/similarity if THAT
    # also fails. All three remain independently buildable/packageable --
    # this only selects which one THIS recipe uses.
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


def _apply_roma_representation(branches, roma_similarity_strategy, *, representation: str) -> int:
    """Replace every RoMa correspondence provider's representation, in
    place, across ``branches`` (plain ``RegistrationBranch``es wrapping a
    ``MaskRegistrationPipeline``) plus the RoMa-similarity ``tool_only``
    fallback strategy (reached separately since ``ToolOnlyBranchV2.pipeline``
    is a ``ToolOnlyDispatchPipeline``, not a ``MaskRegistrationPipeline``).
    ``representation="color"`` is a no-op (v1's own default, already what
    every branch is built with). De-duplicates by object identity first,
    since several branches share ONE provider (e.g. ``generic_fallback``
    reuses ``vessel_primary``'s). Returns how many distinct providers were
    patched, for diagnostics/logging."""
    if representation == "color":
        return 0
    if representation != "binary":
        raise ValueError(f"unknown roma_representation: {representation!r}")
    from fido_pipeline.mask_registration import BinaryUnionRepresentation

    patched: dict[int, object] = {}
    for branch in (*branches,):
        provider = getattr(branch.pipeline.recipe, "correspondence_provider", None)
        if provider is not None and hasattr(provider, "representation"):
            patched[id(provider)] = provider
    default_provider = roma_similarity_strategy.pipeline.recipe.correspondence_provider
    if hasattr(default_provider, "representation"):
        patched[id(default_provider)] = default_provider
    for provider in patched.values():
        provider.representation = BinaryUnionRepresentation(threshold=0.5, moving_shape=(512, 512), soft=False)
    return len(patched)


def _apply_dice_class_weights(branches, class_weights: Mapping[str, float]) -> int:
    """Replace every ``ClassAwareDiceRefiner``'s ``class_weights`` reachable
    from ``branches``, in place, de-duplicated by object identity (v1's own
    construction shares ONE refiner across tool_guided_vessel/vessel_primary).
    Returns how many distinct refiner objects were patched."""
    from fido_pipeline.mask_registration.refinement import ClassAwareDiceRefiner

    patched: dict[int, ClassAwareDiceRefiner] = {}
    for branch in branches:
        refiner = getattr(branch.pipeline.recipe, "refiner", None)
        if isinstance(refiner, ClassAwareDiceRefiner):
            patched[id(refiner)] = refiner
    for refiner in patched.values():
        refiner.class_weights = dict(class_weights)
    return len(patched)


def _disable_dice_refinement(branches) -> int:
    """Swap every branch's ``MaskRegistrationPipeline.recipe`` for a copy
    with ``refiner=NoRefinement()`` -- leaves RoMa's own RANSAC-fit
    transform as the final answer for that branch instead of running
    gradient-based Dice refinement on top of it. ``MaskRegistrationRecipe``
    is a frozen dataclass, so this replaces the recipe object (via
    ``dataclasses.replace``) rather than mutating a field on it -- unlike
    ``_apply_roma_representation``/``_apply_dice_class_weights``, which
    mutate a field WITHIN an already-mutable provider/refiner object.
    ``MaskRegistrationPipeline`` itself is a plain class (``self.recipe`` is
    a normal attribute), so reassigning ``branch.pipeline.recipe`` is safe.
    Returns how many branches were patched (branches already using
    ``NoRefinement`` are skipped)."""
    from fido_pipeline.mask_registration.refinement import NoRefinement

    patched = 0
    for branch in branches:
        recipe = branch.pipeline.recipe
        if isinstance(getattr(recipe, "refiner", None), NoRefinement):
            continue
        branch.pipeline.recipe = replace(recipe, refiner=NoRefinement())
        patched += 1
    return patched


def build_registration_pipeline_v2(recipe: PipelineRecipeV2) -> "V2RegistrationPipeline":
    """Assemble the complete v2 pipeline: reuse v1's providers/tool_guided_vessel/
    vessel_primary verbatim, add the new preprocessing chain, the tool_only
    dispatcher, and the unified fallback branch."""
    v1_recipe = production_pipeline_recipe(
        train_root=recipe.train_root, roma_repository=recipe.roma_repository, device=recipe.device,
        run_id=recipe.run_id, checkpoint=recipe.checkpoint, threshold=recipe.threshold,
        split_count=recipe.ensemble_split_count,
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
        elif recipe.cannula_tool_only_method == "keypoint_ray_then_pca_boundary":
            pca_fallback = CannulaPCABoundaryToolOnlyStrategy(
                pca_pipeline=_build_cannula_pca_boundary_pipeline(recipe),
                fallback=roma_similarity_strategy,
            )
            strategies["cannula"] = CannulaKeypointRayToolOnlyStrategy(
                keypoint_pipeline=_build_cannula_keypoint_pipeline(recipe),
                fallback=pca_fallback,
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
    _apply_roma_representation(
        (tool_guided_vessel, vessel_primary, generic_fallback_branch), roma_similarity_strategy,
        representation=recipe.roma_representation,
    )
    if recipe.dice_class_weights is not None:
        _apply_dice_class_weights((tool_guided_vessel, vessel_primary), recipe.dice_class_weights)
    if recipe.disable_dice_refinement:
        _disable_dice_refinement((tool_guided_vessel, vessel_primary, generic_fallback_branch))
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
