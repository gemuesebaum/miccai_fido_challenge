#!/usr/bin/env python3
"""Benchmark the final tuned pipeline (as configured in notebook 25) on every
FIDO Task-2 case with ground truth, using the official AUC definition.

Mirrors notebook 25's current knob values exactly, except: tool_only /
generic_tool_fallback fit ONLY a similarity transform (rotation + uniform
scale + translation) with no follow-up refinement -- SimilarityHomographyEstimator,
refiner=NoRefinement, refine_tool_only='never'. Segmentation uses each
checkpoint's own tuned/calibrated per-class thresholds (SegmenterSpec.threshold=None),
not a flat notebook constant.

Raw OCT volumes are pruned on remote after their projections are cached (see
scripts/cache_oct_projections_and_prune.py) -- this script transparently
substitutes that cache (falling back to a live raw-volume computation when a
case has no cache entry), applying the same flip_horizontal orientation
correction OCTProjectionPreprocessor applies to a live-computed projection
(confirmed empirically correct on raw input) so results are identical
regardless of which source produced the projection.
"""

from __future__ import annotations

import argparse
from dataclasses import replace as dataclass_replace
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner, resolve_device
from fido_pipeline.data import FidoCase, FidoDataset, VolumeGeometry
from fido_pipeline.enface import ProjectionGenerator
from fido_pipeline.matching import RoMaV2Matcher
from fido_pipeline.registration import OpenCVHomographyEstimator, SimilarityHomographyEstimator
from fido_pipeline.mask_registration import (
    ClassAwareDiceRefiner, FailureBranch, FinalDiceCandidateSelector, FundusToolTipCropper,
    GenericToolFallbackBranch, GeometricTestTimeAugmentation, MaskRegistrationPipeline,
    MaskRegistrationRecipe, MultiToolAmbiguousBranch, MultiToolAmbiguousVesselBranch,
    MultiToolPairedBranch, MultiToolPairedVesselBranch, NeverFallback, NoRefinement,
    PassThroughMaskPairProcessor, RegistrationEvidenceAnalyzer, RoMaTestTimeAugmentationProvider,
    SemanticColorRepresentation, SemanticEndpointEvidenceFilter, ToolGuidedVesselBranch,
    ToolIlmGuidedBranch, ToolOnlyBranch, TopFractionCorrespondenceFilter, VesselPrimaryBranch,
)
from fido_pipeline.deployment import (
    CompositeMaskProvider, FidoPipelineRecipe, PrecomputedOCTProjectionPreprocessor, SegmenterSpec,
)
from fido_pipeline.training.datasets import oct_projection_specs_from_names

CACHE_CHANNEL_NAMES = ("full_mean", "full_std", "full_max")


class ProjectionCacheFidoDataset:
    """Wraps FidoDataset; loads OCT input from a precomputed projection cache
    when present (the normal case on remote, where raw volumes are pruned),
    computing it live from the raw volume otherwise. Either way the returned
    ``oct_volume`` is the (3,H,W) UNFLIPPED projection bank in
    CACHE_CHANNEL_NAMES order -- pair with PrecomputedOCTProjectionPreprocessor
    on the OCT mask provider(s), which applies the flip exactly once.
    """

    def __init__(self, raw_root, projection_cache: Path | None) -> None:
        self._dataset = FidoDataset(raw_root)
        self._cache_root = Path(projection_cache) if projection_cache else None
        self._specs = oct_projection_specs_from_names(CACHE_CHANNEL_NAMES)

    @property
    def references(self):
        return self._dataset.references

    def load(self, reference):
        cached_path = (
            None if self._cache_root is None
            else self._cache_root / reference.scenario / f"{reference.frame_id}.npz"
        )
        if cached_path is not None and cached_path.is_file():
            with np.load(cached_path, allow_pickle=False) as archive:
                stored_names = tuple(archive["projection_names"].tolist())
                projection = archive["projections"].astype(np.float32)
            if stored_names != CACHE_CHANNEL_NAMES:
                raise ValueError(f"unexpected cached channel order {stored_names} in {cached_path}")
            with Image.open(reference.microscope_path) as image:
                microscope = np.asarray(image.convert("RGB"), dtype=np.uint8)
            metadata, homography = FidoDataset._load_numerical(reference.numerical_path)
            return FidoCase(
                case_id=reference.case_id, oct_volume=projection, microscope_image=microscope,
                geometry=VolumeGeometry(
                    axis_order=("slow_scan", "axial", "fast_scan"), source=cached_path, expected_shape=None,
                ),
                ground_truth=homography,
                metadata={
                    "scenario": reference.scenario, "frame_id": reference.frame_id,
                    "numerical": metadata, "oct_source": "projection_cache",
                },
            )
        case = self._dataset.load(reference)  # raises normally if genuinely missing both
        projection = np.stack([
            ProjectionGenerator(spec).generate(case).image for spec in self._specs
        ]).astype(np.float32)
        return dataclass_replace(
            case, oct_volume=projection, metadata={**case.metadata, "oct_source": "live_projection"},
        )


def use_precomputed_oct_projections(pipeline) -> None:
    """Swap every OCT specialist's preprocessor for the passthrough-plus-flip
    variant that matches ProjectionCacheFidoDataset's (3,H,W) output."""
    provider = pipeline.oct_mask_provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)

# --- Tuned knobs, copied verbatim from notebook 25 at benchmark time ---
MASK_THRESHOLD = 0.5  # only affects representation/filter/crop/evidence binarization,
                       # NOT segmentation itself -- see SegmenterSpec.threshold=None below

ROMA_SETTING = "turbo"
ROMA_NUM_CORRESPONDENCES = 2_000
ROMA_BALANCED_SAMPLING = True

TOP_FRACTION = 0.7
TOOL_ONLY_TOP_FRACTION = 0.7
ENDPOINT_RADIUS_PX = 8
STRICT_ENDPOINT_RADIUS_PX = 0

REPROJECTION_THRESHOLD_PX = 22.5
MAGSAC_CONFIDENCE = 0.999
MAGSAC_MAX_ITERATIONS = 10_000
TOOL_ONLY_REPROJECTION_THRESHOLD_PX = 22.5

DICE_ITERATIONS = 320
DICE_LEARNING_RATE = 0.32754202294095824
DICE_REGULARIZATION = 1.1968164986297455e-6
DICE_EARLY_STOPPING_PATIENCE = 30
DICE_OPTIMIZATION_SHAPE = (512, 512)
DICE_MOVING_SHAPE = (512, 512)
DICE_CLASS_WEIGHTS = {"vessels": 10.0, "forceps": 1.0, "endoilluminator": 1.0, "cannula": 1.0}

TOOL_GUIDED_CROP_SHAPE = (512, 512)
TOOL_ILM_CROP_SHAPE = (512, 512)
CROP_CONTAIN_MARGIN_PX = 24
TOOL_ONLY_CROP_SHAPE = (256, 256)

DEADLINE_MS = 20_000.0


def build_recipe(
    *, train_root: Path, roma_repository: Path, device: str,
    dice_class_weights: dict | None = None,
    dice_score_mode: str = "dice",
    dice_precision_recall_beta: float = 0.5,
) -> FidoPipelineRecipe:
    """``dice_class_weights``/``dice_score_mode``/``dice_precision_recall_beta``
    override the module-level ``DICE_CLASS_WEIGHTS`` default and
    ``ClassAwareDiceRefiner``'s own defaults -- added for
    ``benchmark_final_pipeline_dice_score_sweep.py`` to compare Dice against
    a precision/recall-weighted loss and different class weightings without
    duplicating this function. Every existing caller (this module's own
    ``main()`` included) that doesn't pass them gets byte-identical behavior
    to before these parameters existed."""
    resolved_device = resolve_device(device)
    resolved_dice_class_weights = DICE_CLASS_WEIGHTS if dice_class_weights is None else dice_class_weights

    representation = SemanticColorRepresentation(threshold=MASK_THRESHOLD, moving_shape=(512, 512), soft=False)
    augmentation = GeometricTestTimeAugmentation(rotations_degrees=(0, 90, 180, 270))
    roma_matcher = RoMaV2Matcher(
        repository=roma_repository, setting=ROMA_SETTING,
        num_correspondences=ROMA_NUM_CORRESPONDENCES, balanced_sampling=ROMA_BALANCED_SAMPLING,
    )
    homography_estimator = OpenCVHomographyEstimator(
        reprojection_threshold=REPROJECTION_THRESHOLD_PX,
        confidence=MAGSAC_CONFIDENCE, max_iterations=MAGSAC_MAX_ITERATIONS,
    )
    # tool_only/generic_tool_fallback: fit ONLY rotation+uniform-scale+translation
    # (4 DOF) directly, no follow-up refinement -- see module docstring.
    tool_only_homography_estimator = SimilarityHomographyEstimator(
        reprojection_threshold=TOOL_ONLY_REPROJECTION_THRESHOLD_PX,
        confidence=MAGSAC_CONFIDENCE, max_iterations=MAGSAC_MAX_ITERATIONS,
    )
    candidate_selector = FinalDiceCandidateSelector()
    fallback_policy = NeverFallback()
    mask_processor = PassThroughMaskPairProcessor()

    standard_filters = (TopFractionCorrespondenceFilter(TOP_FRACTION),)
    strict_filters = (
        SemanticEndpointEvidenceFilter(radius_px=STRICT_ENDPOINT_RADIUS_PX, threshold=MASK_THRESHOLD, require_same_class=True),
        TopFractionCorrespondenceFilter(TOOL_ONLY_TOP_FRACTION),
    )

    dice_refiner = ClassAwareDiceRefiner(
        moving_shape=DICE_MOVING_SHAPE, class_weights=resolved_dice_class_weights,
        iterations=DICE_ITERATIONS, learning_rate=DICE_LEARNING_RATE,
        optimization_shape=DICE_OPTIMIZATION_SHAPE, device=resolved_device,
        regularization=DICE_REGULARIZATION, early_stopping_patience=DICE_EARLY_STOPPING_PATIENCE,
        score_mode=dice_score_mode, precision_recall_beta=dice_precision_recall_beta,
    )
    no_refinement = NoRefinement()

    tool_guided_cropper = FundusToolTipCropper(TOOL_GUIDED_CROP_SHAPE, threshold=MASK_THRESHOLD)
    tool_ilm_cropper = FundusToolTipCropper(
        TOOL_ILM_CROP_SHAPE, threshold=MASK_THRESHOLD,
        must_contain_classes=("ilm",), contain_margin_px=CROP_CONTAIN_MARGIN_PX,
    )
    tool_only_cropper = FundusToolTipCropper(TOOL_ONLY_CROP_SHAPE, threshold=MASK_THRESHOLD)
    multi_tool_paired_cropper = FundusToolTipCropper(TOOL_GUIDED_CROP_SHAPE, threshold=MASK_THRESHOLD)

    def provider(cropper):
        return RoMaTestTimeAugmentationProvider(
            representation=representation, augmentation=augmentation,
            turbo_matcher=roma_matcher, fixed_cropper=cropper,
        )

    def branch_pipeline(name, *, correspondence_provider, correspondence_filters, refiner, estimator=homography_estimator):
        return MaskRegistrationPipeline(MaskRegistrationRecipe(
            name=name, mask_processor=mask_processor,
            correspondence_provider=correspondence_provider, correspondence_filters=correspondence_filters,
            homography_estimator=estimator, refiner=refiner,
            fallback_policy=fallback_policy, candidate_selector=candidate_selector,
            fallback_provider=None, deadline_ms=DEADLINE_MS,
        ))

    uncropped_provider = provider(None)
    tight_provider = provider(tool_only_cropper)
    paired_provider = provider(multi_tool_paired_cropper)
    tool_only_pipeline = branch_pipeline(
        "tool_only", correspondence_provider=tight_provider,
        correspondence_filters=strict_filters, refiner=no_refinement,
        estimator=tool_only_homography_estimator,
    )

    multi_tool_paired_vessel = MultiToolPairedVesselBranch(branch_pipeline(
        "multi_tool_paired_vessel", correspondence_provider=paired_provider,
        correspondence_filters=standard_filters, refiner=dice_refiner,
    ))
    multi_tool_paired = MultiToolPairedBranch(branch_pipeline(
        "multi_tool_paired", correspondence_provider=paired_provider,
        correspondence_filters=standard_filters, refiner=no_refinement,
    ))
    multi_tool_ambiguous_vessel = MultiToolAmbiguousVesselBranch(branch_pipeline(
        "multi_tool_ambiguous_vessel", correspondence_provider=uncropped_provider,
        correspondence_filters=standard_filters, refiner=dice_refiner,
    ))
    multi_tool_ambiguous = MultiToolAmbiguousBranch(branch_pipeline(
        "multi_tool_ambiguous", correspondence_provider=uncropped_provider,
        correspondence_filters=standard_filters, refiner=no_refinement,
    ))
    tool_guided_vessel = ToolGuidedVesselBranch(branch_pipeline(
        "tool_guided_vessel", correspondence_provider=provider(tool_guided_cropper),
        correspondence_filters=standard_filters, refiner=dice_refiner,
    ))
    vessel_primary = VesselPrimaryBranch(branch_pipeline(
        "vessel_primary", correspondence_provider=uncropped_provider,
        correspondence_filters=standard_filters, refiner=dice_refiner,
    ))
    tool_ilm_guided = ToolIlmGuidedBranch(branch_pipeline(
        "tool_ilm_guided", correspondence_provider=provider(tool_ilm_cropper),
        correspondence_filters=standard_filters, refiner=dice_refiner,
    ))
    tool_only = ToolOnlyBranch(tool_only_pipeline)
    generic_tool_fallback = GenericToolFallbackBranch(tool_only_pipeline)

    return FidoPipelineRecipe(
        name="final_pipeline_benchmark",
        cf_vessel_ilm=SegmenterSpec(run=train_root / "hierarchy_redesign_01__cf_vessel_ilm_convnext"),
        cf_tools=SegmenterSpec(run=train_root / "background_softmax_01__cf_tools_no_ilm_convnext"),
        oct_vessel_ilm=SegmenterSpec(run=train_root / "hierarchy_redesign_01__oct_vessel_ilm_convnext"),
        oct_tools=SegmenterSpec(run=train_root / "hierarchy_redesign_01__oct_tools_no_ilm_convnext_square512"),
        multi_tool_paired_vessel=multi_tool_paired_vessel, multi_tool_paired=multi_tool_paired,
        multi_tool_ambiguous_vessel=multi_tool_ambiguous_vessel,
        multi_tool_ambiguous=multi_tool_ambiguous,
        tool_guided_vessel=tool_guided_vessel,
        vessel_primary=vessel_primary, tool_ilm_guided=tool_ilm_guided,
        tool_only=tool_only, generic_tool_fallback=generic_tool_fallback,
        postprocessing="object_consistency", keep_largest_component=False,
        evidence_analyzer=RegistrationEvidenceAnalyzer(threshold=MASK_THRESHOLD),
        refine_tool_only="never", follow_up_refiner=None,
        roma_repository=roma_repository, device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="final_pipeline_similarity_tool_only")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument(
        "--projection-cache", type=Path,
        default=Path("data/processed/oct_projections_mean_std_max"),
        help=(
            "Precomputed OCT projection cache (scripts/cache_oct_projections_and_prune.py). "
            "Used whenever a case's raw OCT volume is unavailable (e.g. pruned on remote); "
            "pass a nonexistent path to force live computation from raw volumes only."
        ),
    )
    args = parser.parse_args()

    recipe = build_recipe(train_root=args.train_root, roma_repository=args.roma_repository, device=args.device)
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={"recipe": "final_pipeline_similarity_tool_only", "device": args.device},
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(summary)


if __name__ == "__main__":
    main()
