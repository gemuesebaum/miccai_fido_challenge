"""Per-tool-class dispatch for the single-tool ("tool_only") scenario.

v1 has exactly one strategy for "insufficient vessels, one unambiguous
shared tool": heuristic CF tip-crop -> RoMa v2 -> similarity-transform fit,
regardless of which tool it is. This session's cannula-specific work
(keypoint-ray registration, ``registration_freedom='rotation'``,
``rotation_range_deg=5``, ``CorrectedTipDefiner``, precision/recall-weighted
Tversky score at ``beta=0.25``, bounded scale search) beat that heuristic by
a validated +0.066 mean AUC on the full 472-case cannula population, with a
RoMa fallback for the ~1.7% of cases where tip detection itself fails.
That's a CANNULA-specific result, not a general one -- forceps has no
equivalent dedicated method yet, so it (and anything else) keeps using the
original RoMa/similarity approach.

``ToolOnlyDispatchPipeline`` is the seam: same
``MaskRegistrationPipeline.register(pair) -> MaskRegistrationResult``
contract every other branch already satisfies (so it drops into
``RuleBasedMaskRegistrationPipeline``/``VesselFirstRegistrationPolicy``
completely unchanged), but picks a per-tool-class ``ToolOnlyRegistrationStrategy``
instead of always running the same one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from fido_pipeline.data.models import FidoCase
from fido_pipeline.keypoint_registration import CorrectedTipDefiner, ToolKeypointRegistrationPipeline
from fido_pipeline.keypoint_registration.pca_boundary import PCABoundaryCannulaPipeline
from fido_pipeline.registration.baseclass import RegistrationResult

from ..models import MaskPair, MaskRegistrationResult
from ..pipeline import MaskRegistrationPipeline


class ToolOnlyRegistrationStrategy(ABC):
    """One tool class's chosen registration approach for the tool_only
    scenario. ``pair`` is already restricted to exactly one active tool
    class (see ``RuleBasedMaskRegistrationPipeline._matching_pair``);
    ``case`` is the raw ``FidoCase`` the caller is registering, for any
    strategy (like the keypoint-ray one) that needs the actual image rather
    than just its mask.
    """

    @abstractmethod
    def register(self, pair: MaskPair, case: FidoCase) -> RegistrationResult: ...


@dataclass(slots=True)
class RomaSimilarityToolOnlyStrategy(ToolOnlyRegistrationStrategy):
    """The original, general-purpose approach: heuristic CF tip-crop ->
    RoMa v2 -> similarity-transform fit, no refinement. Wraps an existing,
    already-tuned ``MaskRegistrationPipeline`` verbatim (the same object
    v1's own ``tool_only`` branch uses) rather than reconstructing one --
    this IS the v1 tool_only pipeline, just reachable as a fallback here
    too.
    """

    pipeline: MaskRegistrationPipeline

    def register(self, pair: MaskPair, case: FidoCase) -> RegistrationResult:
        result = self.pipeline.register(pair)
        return RegistrationResult(
            homography=result.homography, method=result.method,
            runtime_ms=result.runtime_ms, success=result.success,
            diagnostics=result.diagnostics,
        )


@dataclass(slots=True)
class CannulaKeypointRayToolOnlyStrategy(ToolOnlyRegistrationStrategy):
    """Validated this session: tip-crop keypoint detection (CF: image-input;
    OCT: mask-input) -> skeleton-ray axis estimate -> tip+axis+Tversky
    registrar with ``registration_freedom='rotation'``, ``rotation_range_deg=5``,
    ``score_mode='precision_recall'``, ``tversky_beta=0.25`` (NOT called
    "tversky" in any of this session's own reporting -- precision/recall
    weighted is the accurate name; the class/method names below are the
    library's, not new terminology). Falls back to ``fallback`` whenever tip
    detection itself fails on either modality (``result.success=False``) --
    the same 1.7% failure rate measured against the full 472-case cannula
    population, well below what it costs in mean AUC everywhere else.
    """

    keypoint_pipeline: ToolKeypointRegistrationPipeline
    fallback: ToolOnlyRegistrationStrategy

    def register(self, pair: MaskPair, case: FidoCase) -> RegistrationResult:
        started = perf_counter()
        result = self.keypoint_pipeline.run(case)
        if not result.success:
            fallback_result = self.fallback.register(pair, case)
            fallback_result.diagnostics = {
                **fallback_result.diagnostics,
                "cannula_keypoint_ray_attempted": True,
                "cannula_keypoint_ray_failure_reason": result.failure_reason,
            }
            fallback_result.method = f"cannula_keypoint_ray_fallback_then_{fallback_result.method}"
            return fallback_result

        # result.homography is ALREADY a source-space (not mask-space)
        # homography -- see compose_source_homography, used internally by
        # ToolKeypointRegistrationPipeline.finish(). Every other branch's
        # RegistrationResult.homography is mask-space; FidoRegistrationPipeline.
        # register_masks() unconditionally re-applies
        # inv(fixed_source_to_mask) @ mask_h @ moving_source_to_mask on
        # whatever this returns. Convert back to mask-space here (the exact
        # inverse of that formula) using the SAME source_to_mask matrices
        # already threaded through pair.metadata, rather than special-casing
        # "this one result is already final" anywhere in the caller.
        fixed_source_to_mask = pair.metadata["fixed_source_to_mask"]
        moving_source_to_mask = pair.metadata["moving_source_to_mask"]
        mask_homography = (
            fixed_source_to_mask @ result.homography @ np.linalg.inv(moving_source_to_mask)
        )
        mask_homography = mask_homography / mask_homography[2, 2]
        return RegistrationResult(
            homography=mask_homography, method="cannula_keypoint_ray",
            runtime_ms=(perf_counter() - started) * 1000, success=True,
            diagnostics={
                "cannula_keypoint_ray_fit_scale": result.fit.scale if result.fit else None,
                "cannula_keypoint_ray_fit_score": result.fit.score if result.fit else None,
            },
        )


@dataclass(slots=True)
class CannulaPCABoundaryToolOnlyStrategy(ToolOnlyRegistrationStrategy):
    """Alternative to ``CannulaKeypointRayToolOnlyStrategy``: no
    tip-detection model at all -- full-mask PCA axis, a top-or-left
    boundary heuristic for the tip, and a radius-bounded PCA refit (grown
    from the tip, capped at the image boundary) to correct the tool
    direction before scale/rotation optimization (see
    ``keypoint_registration.pca_boundary``, promoted from notebook 44's
    exploration). Selected via ``PipelineRecipeV2.cannula_tool_only_method
    = "pca_boundary"`` -- coexists with, and never replaces,
    ``CannulaKeypointRayToolOnlyStrategy``; both remain independently
    selectable so either can be built/benchmarked/packaged on demand.
    """

    pca_pipeline: PCABoundaryCannulaPipeline
    fallback: ToolOnlyRegistrationStrategy

    def register(self, pair: MaskPair, case: FidoCase) -> RegistrationResult:
        started = perf_counter()
        result = self.pca_pipeline.run(case)
        if not result.success:
            fallback_result = self.fallback.register(pair, case)
            fallback_result.diagnostics = {
                **fallback_result.diagnostics,
                "cannula_pca_boundary_attempted": True,
                "cannula_pca_boundary_failure_reason": result.failure_reason,
            }
            fallback_result.method = f"cannula_pca_boundary_fallback_then_{fallback_result.method}"
            return fallback_result

        # Same source-space -> mask-space conversion as
        # CannulaKeypointRayToolOnlyStrategy -- PCABoundaryCannulaPipeline.run()
        # also returns a source-space homography via compose_source_homography.
        fixed_source_to_mask = pair.metadata["fixed_source_to_mask"]
        moving_source_to_mask = pair.metadata["moving_source_to_mask"]
        mask_homography = (
            fixed_source_to_mask @ result.homography @ np.linalg.inv(moving_source_to_mask)
        )
        mask_homography = mask_homography / mask_homography[2, 2]
        return RegistrationResult(
            homography=mask_homography, method="cannula_pca_boundary",
            runtime_ms=(perf_counter() - started) * 1000, success=True,
            diagnostics={
                "cannula_pca_boundary_fit_scale": result.fit.scale if result.fit else None,
                "cannula_pca_boundary_fit_score": result.fit.score if result.fit else None,
            },
        )


@dataclass(slots=True)
class ToolOnlyDispatchPipeline:
    """Duck-types ``MaskRegistrationPipeline``'s ``register(pair) ->
    MaskRegistrationResult`` contract so it drops into
    ``RuleBasedMaskRegistrationPipeline`` unchanged, but picks a
    per-tool-class ``ToolOnlyRegistrationStrategy`` instead of always
    running the same one.

    ``register(pair)`` alone has no access to the raw case (the interface
    it must match has none) -- ``set_case`` stashes it immediately before
    ``RuleBasedMaskRegistrationPipeline.register(pair)`` is called (see
    ``V2RegistrationPipeline.predict``), read back here. Single-threaded,
    called once per case, no concurrency to worry about.
    """

    strategies: dict[str, ToolOnlyRegistrationStrategy]
    default: ToolOnlyRegistrationStrategy
    _case: FidoCase | None = None

    def set_case(self, case: FidoCase) -> None:
        self._case = case

    def register(self, pair: MaskPair) -> MaskRegistrationResult:
        if self._case is None:
            raise RuntimeError("set_case() must be called before register()")
        tool_classes = tuple(
            name for name in pair.class_names
            if name in ("forceps", "endoilluminator", "cannula")
            and pair.class_names.index(name) in pair.active_class_indices
        )
        tool_class = tool_classes[0] if len(tool_classes) == 1 else None
        strategy = self.strategies.get(tool_class, self.default) if tool_class else self.default
        result = strategy.register(pair, self._case)
        return MaskRegistrationResult(
            homography=result.homography, success=result.success, method=result.method,
            runtime_ms=result.runtime_ms, processed_pair=pair,
            correspondences=None, filtered_correspondences=None, initial=None, candidates=[],
            diagnostics={**result.diagnostics, "tool_only_dispatch_class": tool_class},
        )
