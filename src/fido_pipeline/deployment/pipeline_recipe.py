"""One top-level recipe exposing every constructed pipeline step.

``FidoPipelineRecipe`` is the single object you hand knobs to. Segmentation
is 4 ``SegmenterSpec``s (cf_vessel_ilm / cf_tools / oct_vessel_ilm /
oct_tools), each naming a run + checkpoint + an optional threshold override.

Registration is the 10-branch decision tree, and each branch is handed its
own, already-built ``MaskRegistrationPipeline`` -- there is no hidden
per-call reconstruction and no string-keyed registry standing between you
and the actual objects. Replace one branch's whole pipeline, or reach one
level deeper and replace a single object nested inside it (its correspondence
provider's cropper, its refiner, one filter) -- either way the change is a
plain attribute assignment on something you can also just print and read.

``default_registration_branches`` builds the tuned default set once,
sharing every object two branches can use unmodified (one loaded RoMa v2
model/matcher, one representation/augmentation pair, one Dice refiner, one
mask processor, one homography estimator/candidate selector/fallback
policy) and constructing a distinct object only where a branch genuinely
needs one (a differently-shaped ``FundusToolTipCropper`` and therefore a
distinct correspondence provider; ``NoRefinement`` vs the shared Dice
refiner). ``tool_only``/``generic_tool_fallback`` need identical matching
behavior, so they are handed the exact same pipeline instance;
``multi_tool_paired``/``multi_tool_paired_vessel`` and
``multi_tool_ambiguous``/``multi_tool_ambiguous_vessel`` each share the
same correspondence provider within their pair (identical crop) but differ
in refiner (``NoRefinement`` vs the shared Dice refiner).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fido_pipeline.benchmarking import resolve_device
from fido_pipeline.mask_registration import (
    ClassAwareDiceRefiner, FailureBranch, FinalDiceCandidateSelector, FundusToolTipCropper,
    GenericToolFallbackBranch, GeometricTestTimeAugmentation, MaskRegistrationPipeline,
    MaskRegistrationRecipe, MultiToolAmbiguousBranch, MultiToolAmbiguousVesselBranch,
    MultiToolPairedBranch, MultiToolPairedVesselBranch, NeverFallback, NoRefinement,
    PassThroughMaskPairProcessor, RegistrationEvidenceAnalyzer, RoMaTestTimeAugmentationProvider,
    RuleBasedMaskRegistrationPipeline, SemanticColorRepresentation, SemanticEndpointEvidenceFilter,
    ToolGuidedVesselBranch, ToolIlmGuidedBranch, ToolOnlyBranch, TopFractionCorrespondenceFilter,
    VesselFirstRegistrationPolicy, VesselPrimaryBranch,
)
from fido_pipeline.matching import RoMaV2Matcher
from fido_pipeline.registration import OpenCVHomographyEstimator, SimilarityHomographyEstimator

from .baseclass import MaskProvider
from .bundle import SubmissionBundleBuilder, resolve_checkpoint
from .factory import SubmissionPipelineFactory
from .pipeline import FidoRegistrationPipeline


@dataclass
class SegmenterSpec:
    """One trained specialist: which checkpoint, and its threshold knob.

    ``threshold=None`` uses the checkpoint's own calibrated per-class
    thresholds (the tuned default) -- set a single float to override every
    class uniformly, or a ``{class_name: threshold}`` mapping to override
    individually while leaving the rest at their tuned values.
    """

    run: Path
    checkpoint: str = "best"  # "best" | "ema" | "auto"
    threshold: float | Mapping[str, float] | None = None
    architecture: str | None = None  # None = auto-inferred from the run's own run.json


@dataclass
class SegmenterEnsembleSpec:
    """Probability-mean ensemble occupying one specialist slot."""

    members: Sequence[SegmenterSpec]

    def __post_init__(self) -> None:
        self.members = tuple(self.members)
        if len(self.members) < 2:
            raise ValueError("a segmenter ensemble requires at least two members")


@dataclass
class FidoPipelineRecipe:
    """Every step of the segmentation -> mask provider -> registration
    pipeline as one inspectable, editable object."""

    name: str

    # === 1. Segmentation / mask provider step -- one spec per category ===
    cf_vessel_ilm: SegmenterSpec | SegmenterEnsembleSpec
    cf_tools: SegmenterSpec | SegmenterEnsembleSpec
    oct_vessel_ilm: SegmenterSpec | SegmenterEnsembleSpec
    oct_tools: SegmenterSpec | SegmenterEnsembleSpec

    # === 2. Registration decision tree -- one fully pre-built branch per
    # scenario. Each branch's own ``.pipeline.recipe`` names its mask
    # processor, correspondence provider (RoMa matcher + optional tip
    # cropper), correspondence filters, homography estimator, refiner,
    # fallback policy, and candidate selector -- inspect or reassign any of
    # them directly. See ``default_registration_branches`` for which
    # objects are shared across branches vs distinct. ===
    multi_tool_paired_vessel: MultiToolPairedVesselBranch
    multi_tool_paired: MultiToolPairedBranch
    multi_tool_ambiguous_vessel: MultiToolAmbiguousVesselBranch
    multi_tool_ambiguous: MultiToolAmbiguousBranch
    tool_guided_vessel: ToolGuidedVesselBranch
    vessel_primary: VesselPrimaryBranch
    tool_ilm_guided: ToolIlmGuidedBranch
    tool_only: ToolOnlyBranch
    generic_tool_fallback: GenericToolFallbackBranch

    postprocessing: str = "object_consistency"  # or "passthrough"
    keep_largest_component: bool = False
    tool_union_threshold: float = .5

    failure = FailureBranch()  # stateless, never needs a pipeline -- always shared

    evidence_analyzer: RegistrationEvidenceAnalyzer = field(default_factory=RegistrationEvidenceAnalyzer)
    # Gates the second-pass bilateral refinement that can follow a
    # successful tool_only/generic_tool_fallback initial fit: "auto" (only
    # when ILM is bilaterally present), "always", or "never". Required
    # (non-None) below whenever this is not "never".
    refine_tool_only: str = "auto"
    follow_up_refiner: object | None = None
    verbose: bool = True

    roma_repository: Path = Path("external/romav2")
    device: str = "auto"

    # === Assembly ===

    def build_providers(self) -> tuple[MaskProvider, MaskProvider]:
        """Load the 4 checkpoints and compose the fundus/OCT mask providers."""
        builder = SubmissionBundleBuilder(configuration={
            "postprocessing": self.postprocessing,
            "keep_largest_component": self.keep_largest_component,
            "tool_union_threshold": self.tool_union_threshold,
            "oct_class_mapping": {
                "vessels": "vessels", "ilm": "ilm", "forceps": "forceps",
                "endoilluminator": "endoilluminator", "cannula": "cannula",
            },
        })
        for slot in (self.cf_vessel_ilm, self.cf_tools):
            for spec in self._members(slot):
                builder.add_fundus(
                    resolve_checkpoint(spec.run, spec.checkpoint),
                    architecture=spec.architecture, threshold=spec.threshold,
                )
        for slot in (self.oct_vessel_ilm, self.oct_tools):
            for spec in self._members(slot):
                builder.add_oct(
                    resolve_checkpoint(spec.run, spec.checkpoint),
                    architecture=spec.architecture, threshold=spec.threshold,
                )
        factory = SubmissionPipelineFactory(roma_repository=self.roma_repository, device=self.device)
        return factory.providers_from_bundle(builder.build())

    def build_registration_pipeline(self) -> RuleBasedMaskRegistrationPipeline:
        """Wire the 10 branches (in their fixed precedence) into the decision tree."""
        branches = (
            self.multi_tool_paired_vessel, self.multi_tool_paired,
            self.multi_tool_ambiguous_vessel, self.multi_tool_ambiguous,
            self.tool_guided_vessel, self.vessel_primary,
            self.tool_ilm_guided, self.tool_only, self.generic_tool_fallback, self.failure,
        )
        return RuleBasedMaskRegistrationPipeline(
            VesselFirstRegistrationPolicy(branches),
            evidence_analyzer=self.evidence_analyzer,
            refine_tool_only=self.refine_tool_only, follow_up_refiner=self.follow_up_refiner,
            verbose=self.verbose,
        )

    def build_pipeline(self) -> FidoRegistrationPipeline:
        """Build the complete, ready-to-run segmentation -> registration pipeline."""
        fundus, oct_provider = self.build_providers()
        registration = self.build_registration_pipeline()
        return FidoRegistrationPipeline(
            fundus_mask_provider=fundus, oct_mask_provider=oct_provider,
            registration_pipeline=registration,
        )

    @staticmethod
    def _members(
        slot: SegmenterSpec | SegmenterEnsembleSpec,
    ) -> tuple[SegmenterSpec, ...]:
        return slot.members if isinstance(slot, SegmenterEnsembleSpec) else (slot,)


def default_registration_branches(
    *, roma_repository: str | Path, device: str = "auto", matcher=None,
    dice_learning_rate: float = 0.32754202294095824,
    dice_iterations: int = 320,
    dice_regularization: float = 1.1968164986297455e-6,
    dice_early_stopping_patience: int = 30,
    tool_guided_crop_size: int = 512,
    tool_only_crop_size: int = 256,
) -> tuple[
    MultiToolPairedVesselBranch, MultiToolPairedBranch,
    MultiToolAmbiguousVesselBranch, MultiToolAmbiguousBranch,
    ToolGuidedVesselBranch, VesselPrimaryBranch,
    ToolIlmGuidedBranch, ToolOnlyBranch, GenericToolFallbackBranch,
]:
    """Build the tuned decision tree's 9 non-failure branches.

    Shares one loaded RoMa v2 model, one representation/augmentation pair,
    one homography estimator/candidate selector/fallback policy/mask
    processor, and one Dice refiner across every branch that can use them
    unmodified. Builds a distinct ``FundusToolTipCropper`` (and therefore a
    distinct ``RoMaTestTimeAugmentationProvider``) only where the crop
    genuinely differs: none (multi_tool_ambiguous*/vessel_primary), 512x512
    (tool_guided_vessel), 512x512 grown to contain ILM (tool_ilm_guided),
    512x512 anchored on a resolved forceps/cannula pair
    (multi_tool_paired*), or 256x256 (tool_only/generic_tool_fallback --
    which, being otherwise identical, share one pipeline instance outright).
    """
    resolved_device = resolve_device(device)

    representation = SemanticColorRepresentation(threshold=0.5, moving_shape=(512, 512), soft=False)
    augmentation = GeometricTestTimeAugmentation(rotations_degrees=(0, 90, 180, 270))
    matcher = matcher or RoMaV2Matcher(
        repository=roma_repository, setting="turbo", num_correspondences=2_000, balanced_sampling=True,
    )
    homography_estimator = OpenCVHomographyEstimator(
        reprojection_threshold=22.425237327402055, confidence=0.999, max_iterations=10_000,
    )
    # tool_only/generic_tool_fallback correspondences are all clustered in
    # one small tip crop with no other shared structure -- fit a similarity
    # transform (rotation + uniform scale + translation, 4 DOF) directly
    # rather than a full projective homography, which such a cluster cannot
    # constrain and which extrapolates badly beyond the crop. See
    # SimilarityHomographyEstimator.
    tool_only_homography_estimator = SimilarityHomographyEstimator(
        reprojection_threshold=5.0, confidence=0.999, max_iterations=10_000,
    )
    candidate_selector = FinalDiceCandidateSelector()
    fallback_policy = NeverFallback()
    mask_processor = PassThroughMaskPairProcessor()
    standard_filters = (
        SemanticEndpointEvidenceFilter(radius_px=8, threshold=0.5, require_same_class=True),
        TopFractionCorrespondenceFilter(0.6905390123985046),
    )
    # A tool-only rescue must not trust background RoMa matches: endpoints
    # must lie directly on the same selected tool mask (radius_px=0).
    strict_filters = (
        SemanticEndpointEvidenceFilter(radius_px=0, threshold=0.5, require_same_class=True),
        TopFractionCorrespondenceFilter(0.6905390123985046),
    )
    dice_refiner = ClassAwareDiceRefiner(
        moving_shape=(512, 512),
        class_weights={"vessels": 7.32038031528287, "forceps": 1.0, "endoilluminator": 0.5, "cannula": 0.5},
        iterations=dice_iterations, learning_rate=dice_learning_rate, optimization_shape=(512, 512),
        device=resolved_device, regularization=dice_regularization,
        early_stopping_patience=dice_early_stopping_patience,
    )
    no_refinement = NoRefinement()

    tool_guided_shape = (int(tool_guided_crop_size),) * 2
    tool_only_shape = (int(tool_only_crop_size),) * 2
    tool_guided_cropper = FundusToolTipCropper(tool_guided_shape, threshold=0.5)
    tool_ilm_cropper = FundusToolTipCropper(
        tool_guided_shape, threshold=0.5, must_contain_classes=("ilm",), contain_margin_px=24,
    )
    tool_only_cropper = FundusToolTipCropper(tool_only_shape, threshold=0.5)
    # multi_tool_paired*: >=2 tool components overall, but a forceps/cannula
    # pair is still resolvable 1:1 -- crop on that pair anyway (see
    # RegistrationBranch.tip_class / _paired_tool_class in adaptive.py).
    multi_tool_paired_cropper = FundusToolTipCropper(tool_guided_shape, threshold=0.5)

    def provider(cropper: FundusToolTipCropper | None) -> RoMaTestTimeAugmentationProvider:
        return RoMaTestTimeAugmentationProvider(
            representation=representation, augmentation=augmentation,
            turbo_matcher=matcher, fixed_cropper=cropper,
        )

    def pipeline(
        name, *, correspondence_provider, correspondence_filters, refiner,
        estimator=homography_estimator,
    ) -> MaskRegistrationPipeline:
        return MaskRegistrationPipeline(MaskRegistrationRecipe(
            name=name, mask_processor=mask_processor,
            correspondence_provider=correspondence_provider,
            correspondence_filters=correspondence_filters,
            homography_estimator=estimator, refiner=refiner,
            fallback_policy=fallback_policy, candidate_selector=candidate_selector,
            fallback_provider=None, deadline_ms=20_000.0,
        ))

    uncropped_provider = provider(None)
    tight_provider = provider(tool_only_cropper)
    paired_provider = provider(multi_tool_paired_cropper)
    tool_only_pipeline = pipeline(
        "tool_only", correspondence_provider=tight_provider,
        correspondence_filters=strict_filters, refiner=no_refinement,
        estimator=tool_only_homography_estimator,
    )

    return (
        MultiToolPairedVesselBranch(pipeline(
            "multi_tool_paired_vessel", correspondence_provider=paired_provider,
            correspondence_filters=standard_filters, refiner=dice_refiner,
        )),
        MultiToolPairedBranch(pipeline(
            "multi_tool_paired", correspondence_provider=paired_provider,
            correspondence_filters=standard_filters, refiner=no_refinement,
        )),
        MultiToolAmbiguousVesselBranch(pipeline(
            "multi_tool_ambiguous_vessel", correspondence_provider=uncropped_provider,
            correspondence_filters=standard_filters, refiner=dice_refiner,
        )),
        MultiToolAmbiguousBranch(pipeline(
            "multi_tool_ambiguous", correspondence_provider=uncropped_provider,
            correspondence_filters=standard_filters, refiner=no_refinement,
        )),
        ToolGuidedVesselBranch(pipeline(
            "tool_guided_vessel", correspondence_provider=provider(tool_guided_cropper),
            correspondence_filters=standard_filters, refiner=dice_refiner,
        )),
        VesselPrimaryBranch(pipeline(
            "vessel_primary", correspondence_provider=uncropped_provider,
            correspondence_filters=standard_filters, refiner=dice_refiner,
        )),
        ToolIlmGuidedBranch(pipeline(
            "tool_ilm_guided", correspondence_provider=provider(tool_ilm_cropper),
            correspondence_filters=standard_filters, refiner=dice_refiner,
        )),
        ToolOnlyBranch(tool_only_pipeline),
        # Identical matching needs to tool_only -- literally the same pipeline.
        GenericToolFallbackBranch(tool_only_pipeline),
    )


def default_fido_pipeline_recipe(
    name: str, *,
    cf_vessel_ilm: SegmenterSpec | SegmenterEnsembleSpec,
    cf_tools: SegmenterSpec | SegmenterEnsembleSpec,
    oct_vessel_ilm: SegmenterSpec | SegmenterEnsembleSpec,
    oct_tools: SegmenterSpec | SegmenterEnsembleSpec,
    roma_repository: str | Path = Path("external/romav2"), device: str = "auto",
    **overrides,
) -> FidoPipelineRecipe:
    """Build the tuned recipe end to end.

    Reassign any field afterwards -- a whole branch's ``.pipeline``, or one
    object nested inside it, e.g.
    ``recipe.tool_only.pipeline.recipe.correspondence_provider.fixed_cropper.crop_shape``
    -- then call ``build_pipeline()`` again to see exactly that change.
    """
    branches = default_registration_branches(roma_repository=roma_repository, device=device)
    (
        multi_tool_paired_vessel, multi_tool_paired,
        multi_tool_ambiguous_vessel, multi_tool_ambiguous,
        tool_guided_vessel, vessel_primary,
        tool_ilm_guided, tool_only, generic_tool_fallback,
    ) = branches
    return FidoPipelineRecipe(
        name=name, cf_vessel_ilm=cf_vessel_ilm, cf_tools=cf_tools,
        oct_vessel_ilm=oct_vessel_ilm, oct_tools=oct_tools,
        multi_tool_paired_vessel=multi_tool_paired_vessel, multi_tool_paired=multi_tool_paired,
        multi_tool_ambiguous_vessel=multi_tool_ambiguous_vessel,
        multi_tool_ambiguous=multi_tool_ambiguous,
        tool_guided_vessel=tool_guided_vessel,
        vessel_primary=vessel_primary, tool_ilm_guided=tool_ilm_guided,
        tool_only=tool_only, generic_tool_fallback=generic_tool_fallback,
        # tool_only/generic_tool_fallback already fit their final answer
        # directly (see tool_only_homography_estimator above) -- no separate
        # follow-up refinement pass needed.
        refine_tool_only="never", follow_up_refiner=None,
        roma_repository=Path(roma_repository), device=device,
        **overrides,
    )
