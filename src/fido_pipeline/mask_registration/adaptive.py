"""Vessel-first, evidence-driven mask registration with an inspectable trace."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from .correspondence import FundusToolTipCropper, RoMaTestTimeAugmentationProvider
from .filters import SemanticEndpointEvidenceFilter
from .models import MaskPair, MaskRegistrationResult
from .pipeline import MaskRegistrationPipeline
from .preprocessing import PassThroughMaskPairProcessor
from .refinement import NoRefinement


TOOL_CLASSES = ("forceps", "endoilluminator", "cannula")


@dataclass(frozen=True, slots=True)
class ToolBlob:
    modality: str
    class_name: str
    pixels: int
    centroid_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class RegistrationEvidence:
    bilateral_classes: tuple[str, ...]
    fixed_vessel_pixels: int
    moving_vessel_pixels: int
    vessels_adequate: bool
    fixed_tools: tuple[ToolBlob, ...]
    moving_tools: tuple[ToolBlob, ...]
    exact_tool_class: str | None
    generic_tool_pair: bool
    tool_ambiguous: bool


@dataclass(frozen=True, slots=True)
class RegistrationPlan:
    branch: str
    active_classes: tuple[str, ...]
    use_tool_tip_crop: bool
    generic_tool_class: bool = False
    reason: str = ""


@dataclass(slots=True)
class RegistrationTrace:
    case_id: str | None
    events: list[dict[str, Any]] = field(default_factory=list)
    evidence: RegistrationEvidence | None = None
    plan: RegistrationPlan | None = None
    input_pair: MaskPair | None = None
    strategy_pair: MaskPair | None = None
    matching_pair: MaskPair | None = None
    result: MaskRegistrationResult | None = None

    def add(self, stage: str, message: str, **values: Any) -> None:
        self.events.append({"stage": stage, "message": message, **values})

    def summary(self) -> dict[str, Any]:
        evidence = self.evidence
        plan = self.plan
        result = self.result
        return {
            "case_id": self.case_id,
            "branch": None if plan is None else plan.branch,
            "reason": None if plan is None else plan.reason,
            "active_classes": () if plan is None else plan.active_classes,
            "bilateral_classes": () if evidence is None else evidence.bilateral_classes,
            "vessel_pixels": None if evidence is None else {
                "fundus": evidence.fixed_vessel_pixels,
                "oct": evidence.moving_vessel_pixels,
            },
            "tools": None if evidence is None else {
                "fundus": tuple(blob.class_name for blob in evidence.fixed_tools),
                "oct": tuple(blob.class_name for blob in evidence.moving_tools),
                "exact_match": evidence.exact_tool_class,
                "ambiguous": evidence.tool_ambiguous,
                "generic_pair": evidence.generic_tool_pair,
            },
            "raw_correspondences": 0 if result is None or result.correspondences is None else len(result.correspondences.confidence),
            "filtered_correspondences": 0 if result is None or result.filtered_correspondences is None else len(result.filtered_correspondences.confidence),
            "tool_speckle_cleanup": (
                {} if self.strategy_pair is None else
                self.strategy_pair.metadata.get("tool_speckle_cleanup", {})
            ),
            "success": False if result is None else result.success,
            "events": tuple(self.events),
        }


class RegistrationEvidenceAnalyzer:
    """Measure bilateral evidence and discover separated tool blobs."""

    def __init__(
        self, *, threshold: float = 0.5, minimum_vessel_pixels: int = 100,
        minimum_tool_pixels: int = 200, tool_discovery_dilation_px: int = 50,
    ) -> None:
        self.threshold = float(threshold)
        self.minimum_vessel_pixels = int(minimum_vessel_pixels)
        self.minimum_tool_pixels = int(minimum_tool_pixels)
        self.tool_discovery_dilation_px = int(tool_discovery_dilation_px)

    def analyze(self, pair: MaskPair) -> RegistrationEvidence:
        present_fixed = self._presence(pair.fixed)
        present_moving = self._presence(pair.moving)
        bilateral = tuple(
            name for index, name in enumerate(pair.class_names)
            if present_fixed[index] and present_moving[index]
        )
        vessel = pair.class_names.index("vessels") if "vessels" in pair.class_names else None
        fixed_vessels = 0 if vessel is None else int(np.count_nonzero(pair.fixed[vessel] >= self.threshold))
        moving_vessels = 0 if vessel is None else int(np.count_nonzero(pair.moving[vessel] >= self.threshold))
        adequate = min(fixed_vessels, moving_vessels) >= self.minimum_vessel_pixels
        # If a semantic tool class exists in both modalities, other predicted
        # tool classes cannot be candidates for this pairing. In particular,
        # small CF hallucinations must not make a valid cannula/cannula pair
        # ambiguous. Only fall back to all tool classes when there is no
        # bilateral class at all; that preserves the last-chance generic-tool
        # branch for a genuine cross-modality class disagreement.
        bilateral_tools = tuple(name for name in bilateral if name in TOOL_CLASSES)
        candidate_tools = bilateral_tools or TOOL_CLASSES
        fixed_tools = self._tool_blobs(
            pair.fixed, pair.class_names, "fundus", candidate_tools,
        )
        moving_tools = self._tool_blobs(
            pair.moving, pair.class_names, "oct", candidate_tools,
        )
        exact = None
        fixed_identities = {blob.class_name for blob in fixed_tools}
        moving_identities = {blob.class_name for blob in moving_tools}
        # Dilation is the fragmentation test: only one surviving component in
        # each modality establishes a one-to-one tool mapping. Multiple
        # same-class components that remain separated after the generous
        # discovery radius are genuinely ambiguous and must not guide a crop.
        ambiguous = len(fixed_tools) != 1 or len(moving_tools) != 1
        if not ambiguous and fixed_tools[0].class_name == moving_tools[0].class_name:
            exact = fixed_tools[0].class_name
        generic = (
            exact is None and len(fixed_tools) == len(moving_tools) == 1
            and fixed_identities != moving_identities
        )
        return RegistrationEvidence(
            bilateral, fixed_vessels, moving_vessels, adequate,
            fixed_tools, moving_tools, exact, generic, ambiguous,
        )

    def _presence(self, probabilities: np.ndarray) -> tuple[bool, ...]:
        return tuple(
            np.count_nonzero(channel >= self.threshold) >= self.minimum_tool_pixels
            for channel in probabilities
        )

    def _tool_blobs(
        self, probabilities, class_names, modality, candidate_classes=TOOL_CLASSES,
    ) -> tuple[ToolBlob, ...]:
        masks = []
        owners = []
        for index, name in enumerate(class_names):
            if name in candidate_classes:
                masks.append(self._remove_raw_speckles(
                    probabilities[index] >= self.threshold,
                ))
                owners.append((name, probabilities[index]))
        if not masks:
            return ()
        union = np.logical_or.reduce(masks).astype(np.uint8)
        radius = self.tool_discovery_dilation_px
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            discovery = cv2.dilate(union, kernel)
        else:
            discovery = union
        count, labels = cv2.connectedComponents(discovery)
        blobs = []
        for component in range(1, count):
            region = labels == component
            original = region & union.astype(bool)
            pixels = int(original.sum())
            if pixels < self.minimum_tool_pixels:
                continue
            scores = [float(channel[original].sum()) for _, channel in owners]
            name = owners[int(np.argmax(scores))][0]
            y, x = np.nonzero(original)
            blobs.append(ToolBlob(modality, name, pixels, (float(x.mean()), float(y.mean()))))
        return tuple(sorted(blobs, key=lambda blob: blob.pixels, reverse=True))

    def clean_tool_mask(self, probability: np.ndarray) -> np.ndarray:
        """Remove tiny tool speckles while preserving dilation-linked fragments."""
        # Crucially, reject raw speckles before dilation. Filtering after
        # dilation can preserve a tiny false component merely because the
        # dilation bridge connected it to the genuine instrument.
        support = self._remove_raw_speckles(probability >= self.threshold).astype(np.uint8)
        radius = self.tool_discovery_dilation_px
        discovery = support
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            discovery = cv2.dilate(support, kernel)
        count, labels = cv2.connectedComponents(discovery)
        retained = np.zeros_like(support, dtype=bool)
        for component in range(1, count):
            original = (labels == component) & support.astype(bool)
            if int(original.sum()) >= self.minimum_tool_pixels:
                retained |= original
        return np.where(retained, probability, 0).astype(np.float32, copy=False)

    def _remove_raw_speckles(self, support: np.ndarray) -> np.ndarray:
        support = np.asarray(support, np.uint8)
        count, labels = cv2.connectedComponents(support)
        cleaned = np.zeros_like(support, dtype=bool)
        for component in range(1, count):
            region = labels == component
            if int(region.sum()) >= self.minimum_tool_pixels:
                cleaned |= region
        return cleaned


class VesselFirstRegistrationPolicy:
    """Choose one deterministic branch; ILM is retained whenever bilateral."""

    def choose(self, evidence: RegistrationEvidence) -> RegistrationPlan:
        ilm = ("ilm",) if "ilm" in evidence.bilateral_classes else ()
        if evidence.vessels_adequate:
            if evidence.exact_tool_class is not None:
                return RegistrationPlan(
                    "tool_guided_vessel", ("vessels", *ilm, evidence.exact_tool_class), True,
                    reason="adequate bilateral vessels and one unambiguous shared tool",
                )
            return RegistrationPlan(
                "vessel_primary", ("vessels", *ilm), False,
                reason="adequate bilateral vessels; tool absent, conflicting, or ambiguous",
            )
        if evidence.exact_tool_class is not None:
            return RegistrationPlan(
                "tool_only", (*ilm, evidence.exact_tool_class), True,
                reason="insufficient vessel evidence; one unambiguous shared tool",
            )
        if evidence.generic_tool_pair:
            return RegistrationPlan(
                "generic_tool_fallback", (*ilm, "forceps"), True, True,
                reason="insufficient vessels; one tool in each image but predicted classes disagree",
            )
        return RegistrationPlan(
            "failure", ilm, False,
            reason="neither adequate bilateral vessels nor an unambiguous tool pair",
        )


class RuleBasedMaskRegistrationPipeline:
    """Adaptive wrapper around a proven recipe-driven registration pipeline."""

    def __init__(
        self, base_pipeline: MaskRegistrationPipeline, *,
        evidence_analyzer: RegistrationEvidenceAnalyzer | None = None,
        policy: VesselFirstRegistrationPolicy | None = None,
        tool_guided_crop_shape: tuple[int, int] = (512, 512),
        tool_only_crop_shape: tuple[int, int] = (256, 256),
        tool_crop_shape: tuple[int, int] | None = None,
        verbose: bool = True,
    ) -> None:
        self.base_pipeline = base_pipeline
        self.evidence_analyzer = evidence_analyzer or RegistrationEvidenceAnalyzer()
        self.policy = policy or VesselFirstRegistrationPolicy()
        # ``tool_crop_shape`` remains a compatibility alias for older callers.
        if tool_crop_shape is not None:
            tool_guided_crop_shape = tool_only_crop_shape = tool_crop_shape
        self.tool_guided_crop_shape = tuple(tool_guided_crop_shape)
        self.tool_only_crop_shape = tuple(tool_only_crop_shape)
        self.verbose = bool(verbose)
        self.last_trace: RegistrationTrace | None = None

    def register(self, pair: MaskPair) -> MaskRegistrationResult:
        started = perf_counter()
        trace = RegistrationTrace(pair.case_id, input_pair=pair)
        self.last_trace = trace
        exclusive_pair = self._enforce_tool_exclusivity(pair)
        evidence = self.evidence_analyzer.analyze(exclusive_pair)
        plan = self.policy.choose(evidence)
        trace.evidence, trace.plan = evidence, plan
        trace.add("evidence", "analyzed bilateral masks", bilateral=evidence.bilateral_classes)
        trace.add("decision", plan.reason, branch=plan.branch, active_classes=plan.active_classes)
        self._report(trace.events[-1])
        strategy_pair = self._strategy_pair(exclusive_pair, evidence, plan)
        trace.strategy_pair = strategy_pair
        if plan.branch == "failure":
            result = self._failure(strategy_pair, plan.reason, started, trace)
            trace.result = result
            return result
        tool_only_matching = plan.branch in {"tool_only", "generic_tool_fallback"}
        matching_pair = (
            self._matching_pair(strategy_pair, plan) if tool_only_matching else strategy_pair
        )
        trace.matching_pair = matching_pair
        pipeline = self._pipeline_for(plan, matching_only=tool_only_matching)
        result = pipeline.register(matching_pair)
        # Tool-only RoMa and MAGSAC must see literally only the selected tool.
        # Once that geometric initialization exists, bilateral ILM is restored
        # for the class-aware refinement, as required by the global policy.
        refine_tool_initialization = (
            tool_only_matching and "ilm" in plan.active_classes
            and result.initial is not None and result.initial.success
        )
        if refine_tool_initialization:
            refined = self.base_pipeline.recipe.refiner.refine(strategy_pair, result.initial)
            result.homography = refined.homography
            result.success = refined.success
            result.method = refined.method
            result.processed_pair = strategy_pair
            result.candidates = [refined]
            result.diagnostics["tool_only_matching_then_bilateral_refinement"] = True
        elif tool_only_matching:
            result.diagnostics["tool_only_matching_then_bilateral_refinement"] = False
            result.diagnostics["refinement_skipped_reason"] = (
                "tool-only evidence: no bilateral vessels or ILM"
                if "ilm" not in plan.active_classes else
                "tool-only homography initialization failed"
            )
        crop = {} if result.correspondences is None else result.correspondences.diagnostics.get("fundus_tool_tip_crop", {})
        trace.add("matching", "RoMa completed", crop=crop, raw_count=0 if result.correspondences is None else len(result.correspondences.confidence))
        trace.add("filtering", "correspondence filtering completed", filtered_count=0 if result.filtered_correspondences is None else len(result.filtered_correspondences.confidence))
        trace.add("refinement", "Dice refinement completed", success=result.success, final_dice=result.diagnostics.get("mean_dice_after"))
        trace.result = result
        result.diagnostics.update({"adaptive_registration": trace.summary(), "decision_branch": plan.branch})
        self._report(trace.events[-1])
        return result

    def _enforce_tool_exclusivity(self, pair: MaskPair) -> MaskPair:
        """Assign every tool pixel to exactly one semantic tool channel.

        Specialist outputs are independent sigmoid probabilities. Therefore a
        location displayed as endoilluminator can simultaneously exceed the
        cannula threshold unless exclusivity is imposed explicitly. Registration
        must use the same unambiguous semantic assignment as visualization.
        """
        tool_indices = tuple(
            index for index, name in enumerate(pair.class_names)
            if name in TOOL_CLASSES
        )
        if not tool_indices:
            return pair

        def exclusive(probabilities):
            result = probabilities.copy()
            tools = probabilities[list(tool_indices)]
            winner = np.argmax(tools, axis=0)
            maximum = np.max(tools, axis=0)
            result[list(tool_indices)] = 0
            foreground = maximum >= self.evidence_analyzer.threshold
            for local, index in enumerate(tool_indices):
                keep = foreground & (winner == local)
                result[index, keep] = probabilities[index, keep]
            return result

        return pair.updated(
            fixed=exclusive(pair.fixed), moving=exclusive(pair.moving),
            metadata={**pair.metadata, "tool_class_exclusivity": "argmax_above_threshold"},
        )

    def _strategy_pair(self, pair, evidence, plan):
        fixed, moving = pair.fixed.copy(), pair.moving.copy()
        # Clean the masks consumed by both RoMa and the tip cropper, not only
        # the evidence counters. Otherwise one peripheral speckle can become
        # the inferred entry point and send the crop to the wrong location.
        cleanup_report = {}
        tip_fixed = fixed.copy()
        for index, name in enumerate(pair.class_names):
            if name in TOOL_CLASSES:
                fixed_before = int(np.count_nonzero(fixed[index] >= self.evidence_analyzer.threshold))
                moving_before = int(np.count_nonzero(moving[index] >= self.evidence_analyzer.threshold))
                cleaned_fixed = self.evidence_analyzer.clean_tool_mask(fixed[index])
                cleaned_moving = self.evidence_analyzer.clean_tool_mask(moving[index])
                tip_fixed[index] = cleaned_fixed
                fixed_after = int(np.count_nonzero(cleaned_fixed >= self.evidence_analyzer.threshold))
                moving_after = int(np.count_nonzero(cleaned_moving >= self.evidence_analyzer.threshold))
                cleanup_report[name] = {
                    "fundus_removed_pixels": fixed_before - fixed_after,
                    "oct_removed_pixels": moving_before - moving_after,
                    "fundus_retained_pixels": fixed_after,
                    "oct_retained_pixels": moving_after,
                }
        if plan.generic_tool_class:
            target = pair.class_names.index("forceps")
            tool_indices = [i for i, name in enumerate(pair.class_names) if name in TOOL_CLASSES]
            fixed[target] = np.max(fixed[tool_indices], axis=0)
            moving[target] = np.max(moving[tool_indices], axis=0)
            tip_fixed[target] = np.max(tip_fixed[tool_indices], axis=0)
            for index in tool_indices:
                if index != target:
                    fixed[index] = moving[index] = 0
                    tip_fixed[index] = 0
        else:
            # Make the semantic restriction physical rather than relying only
            # on active indices. No downstream consumer can accidentally see a
            # non-selected tool channel after this point.
            selected_tools = {
                name for name in plan.active_classes if name in TOOL_CLASSES
            }
            for index, name in enumerate(pair.class_names):
                if name in TOOL_CLASSES and name not in selected_tools:
                    fixed[index] = 0
                    moving[index] = 0
                    tip_fixed[index] = 0
        active = tuple(pair.class_names.index(name) for name in plan.active_classes)
        tip_tool_names = tuple(name for name in plan.active_classes if name in TOOL_CLASSES)
        tip_tool_name = tip_tool_names[0] if plan.use_tool_tip_crop and len(tip_tool_names) == 1 else None
        metadata = {
            **pair.metadata,
            "active_class_indices": active,
            "adaptive_branch": plan.branch,
            "adaptive_reason": plan.reason,
            "bilateral_class_presence": {
                name: name in evidence.bilateral_classes for name in pair.class_names
            },
            "tool_speckle_cleanup": cleanup_report,
            "minimum_tool_component_pixels": self.evidence_analyzer.minimum_tool_pixels,
            "tool_tip_fixed_probabilities": tip_fixed,
            "tool_tip_class_name": tip_tool_name,
            "tool_cleanup_scope": "tip_identification_only",
        }
        return pair.updated(fixed=fixed, moving=moving, metadata=metadata)

    @staticmethod
    def _matching_pair(pair: MaskPair, plan: RegistrationPlan) -> MaskPair:
        tool_names = tuple(name for name in plan.active_classes if name in TOOL_CLASSES)
        active = tuple(pair.class_names.index(name) for name in tool_names)
        return pair.updated(metadata={
            **pair.metadata,
            "active_class_indices": active,
            "matching_active_classes": tool_names,
            "refinement_active_classes": plan.active_classes,
        })

    def _pipeline_for(self, plan, *, matching_only=False):
        recipe = self.base_pipeline.recipe
        provider = copy(recipe.correspondence_provider)
        if isinstance(provider, RoMaTestTimeAugmentationProvider):
            crop_shape = (
                self.tool_only_crop_shape
                if plan.branch in {"tool_only", "generic_tool_fallback"}
                else self.tool_guided_crop_shape
            )
            provider.fixed_cropper = (
                FundusToolTipCropper(crop_shape, threshold=self.evidence_analyzer.threshold)
                if plan.use_tool_tip_crop else None
            )
        filters = recipe.correspondence_filters
        if matching_only:
            # Do not trust background RoMa matches in a tool-only rescue. The
            # endpoints must lie directly on the same selected tool mask.
            filters = tuple(
                stage for stage in filters
                if not isinstance(stage, SemanticEndpointEvidenceFilter)
            )
            filters = (SemanticEndpointEvidenceFilter(
                radius_px=0, threshold=self.evidence_analyzer.threshold,
                require_same_class=True,
            ), *filters)
        adaptive_recipe = replace(
            recipe, name=f"{recipe.name}__{plan.branch}",
            mask_processor=PassThroughMaskPairProcessor(), correspondence_provider=provider,
            correspondence_filters=filters,
            refiner=NoRefinement() if matching_only else recipe.refiner,
        )
        return MaskRegistrationPipeline(adaptive_recipe)

    def _failure(self, pair, reason, started, trace):
        return MaskRegistrationResult(
            homography=np.eye(3), success=False, method="explicit_evidence_failure",
            runtime_ms=(perf_counter() - started) * 1000, processed_pair=pair,
            correspondences=None, filtered_correspondences=None, initial=None, candidates=[],
            diagnostics={"failure_reason": reason, "adaptive_registration": trace.summary()},
        )

    def _report(self, event):
        if self.verbose:
            details = " ".join(f"{key}={value}" for key, value in event.items() if key not in {"stage", "message"})
            print(f"[registration:{event['stage']}] {event['message']}" + (f" | {details}" if details else ""))


class RegistrationTraceVisualizer:
    """Render the evidence, branch, crop, matches, and refinement outcome."""

    def show(self, trace: RegistrationTrace, *, maximum_matches: int = 120, figsize=(20, 12)):
        import matplotlib.pyplot as plt

        if trace.strategy_pair is None:
            raise ValueError("trace has no strategy pair")
        pair, result = trace.strategy_pair, trace.result
        active = tuple(pair.active_class_indices)
        # An explicit evidence failure intentionally has no active channels.
        # Still render the original predicted foreground so the failed
        # decision remains debuggable instead of crashing the visualizer.
        if active:
            fixed = pair.fixed[list(active)].max(axis=0)
            moving = pair.moving[list(active)].max(axis=0)
            evidence_label = ", ".join(trace.plan.active_classes)
        else:
            fixed = pair.fixed.max(axis=0)
            moving = pair.moving.max(axis=0)
            evidence_label = "no active bilateral evidence (showing all predictions)"
        figure, axes = plt.subplots(2, 3, figsize=figsize)
        axes[0, 0].imshow(fixed, cmap="gray")
        axes[0, 0].set_title("Fundus evidence · " + evidence_label)
        axes[0, 1].imshow(moving, cmap="gray")
        axes[0, 1].set_title("OCT evidence · bilateral ILM retained")
        self._decision_panel(axes[0, 2], trace)
        if result is not None:
            match_pair = trace.matching_pair or pair
            match_indices = tuple(match_pair.active_class_indices)
            match_fixed = match_pair.fixed[list(match_indices)].max(axis=0)
            match_moving = match_pair.moving[list(match_indices)].max(axis=0)
            self._matches(axes[1, 0], match_fixed, match_moving, result.correspondences, maximum_matches, "Raw RoMa")
            self._matches(axes[1, 1], match_fixed, match_moving, result.filtered_correspondences, maximum_matches, "Filtered RoMa")
            self._warp_panel(axes[1, 2], fixed, moving, result)
            self._crop(axes[0, 0], result)
        for axis in axes.flat:
            axis.set_axis_off()
        figure.suptitle(f"{trace.case_id or 'case'} · {trace.plan.branch} · {trace.plan.reason}")
        figure.tight_layout()
        plt.show()
        return figure

    def show_refinement(self, trace: RegistrationTrace, *, figsize=(10, 4)):
        """Plot the complete Dice-optimization trace and before/after scores."""
        import matplotlib.pyplot as plt

        result = trace.result
        if result is None or not result.candidates:
            raise ValueError("trace has no registration candidate")
        diagnostics = result.candidates[-1].diagnostics
        history = np.asarray(diagnostics.get("loss_history", ()), dtype=float)
        if not len(history):
            raise ValueError("the selected recipe did not record a refinement history")
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        axes[0].plot(np.arange(1, len(history) + 1), history)
        axes[0].set(xlabel="iteration", ylabel="objective", title="Dice refinement objective")
        before = float(diagnostics.get("mean_dice_before", np.nan))
        after = float(diagnostics.get("mean_dice_after", np.nan))
        axes[1].bar(("initial", "refined"), (before, after), color=("tab:orange", "tab:green"))
        axes[1].set(ylim=(0, 1), ylabel="weighted Dice", title=f"improvement {after-before:+.4f}")
        for axis in axes:
            axis.grid(alpha=.2)
        figure.tight_layout()
        plt.show()
        return figure

    def show_tool_tip_evidence(self, trace: RegistrationTrace, *, figsize=(22, 5)):
        """Show the exact class mask and pixels consumed by tip identification."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        result = trace.result
        if result is None or result.correspondences is None:
            raise ValueError("trace has no RoMa correspondences")
        report = result.correspondences.diagnostics.get("fundus_tool_tip_crop", {})
        if not report.get("applied"):
            raise ValueError(f"tool-tip crop was not applied: {report.get('reason', 'unknown')}")
        if trace.input_pair is None or trace.matching_pair is None:
            raise ValueError("trace does not contain input and matching masks")

        original = trace.input_pair
        matching = trace.matching_pair
        selected = report["identified_tool"]
        selected_index = original.class_names.index(selected)
        matching_index = matching.class_names.index(selected)
        raw_selected = original.fixed[selected_index] >= .5
        tip_tensor = np.asarray(
            matching.metadata.get("tool_tip_fixed_probabilities", matching.fixed)
        )
        exact = tip_tensor[matching_index] >= .5
        match_indices = tuple(matching.active_class_indices)
        matcher_binary = matching.fixed[list(match_indices)].max(axis=0) >= .5

        colors = {
            "forceps": np.asarray((1., .2, .2)),
            "endoilluminator": np.asarray((.2, 1., .3)),
            "cannula": np.asarray((.2, .55, 1.)),
        }
        semantic = np.zeros((*raw_selected.shape, 3), np.float32)
        handles = []
        for name in TOOL_CLASSES:
            if name not in original.class_names:
                continue
            mask = original.fixed[original.class_names.index(name)] >= .5
            semantic[mask] = colors[name]
            handles.append(Patch(color=colors[name], label=f"{name}: {int(mask.sum()):,}px"))

        x0, y0, x1, y1 = report["crop_xyxy_full"]
        tip_x, tip_y = report["tip_xy_full"]
        entry_x, entry_y = report["entry_xy_full"]
        figure, axes = plt.subplots(1, 4, figsize=figsize)
        axes[0].imshow(semantic)
        axes[0].set_title("Original predicted tool classes\n(before adaptive selection)")
        axes[0].legend(handles=handles, loc="upper left", fontsize=8)
        axes[1].imshow(raw_selected, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"Selected bilateral channel only\n{selected} · {int(raw_selected.sum()):,}px")
        axes[2].imshow(exact, cmap="gray", vmin=0, vmax=1)
        axes[2].scatter([entry_x], [entry_y], c="cyan", s=65, marker="o", label="peripheral entry")
        axes[2].scatter([tip_x], [tip_y], c="red", s=75, marker="x", linewidths=2.5, label="tip")
        axes[2].plot([entry_x, tip_x], [entry_y, tip_y], color="yellow", lw=1.5)
        axes[2].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="magenta", lw=2)
        axes[2].set_title(
            f"EXACT mask consumed by tip finder\n{selected} · cleaned {int(exact.sum()):,}px"
        )
        axes[2].legend(loc="upper left", fontsize=8)
        crop = matcher_binary[y0:y1, x0:x1]
        axes[3].imshow(crop, cmap="gray", vmin=0, vmax=1)
        axes[3].scatter([entry_x - x0], [entry_y - y0], c="cyan", s=65)
        axes[3].scatter([tip_x - x0], [tip_y - y0], c="red", s=75, marker="x", linewidths=2.5)
        active_names = tuple(matching.class_names[index] for index in match_indices)
        axes[3].set_title(
            f"ACTUAL bilateral binary crop passed to RoMa\n"
            f"{x1-x0}×{y1-y0}px · {active_names}"
        )
        for axis in axes:
            axis.set_axis_off()
        figure.suptitle(
            f"Tool-tip audit · selected={selected} · candidates={report.get('candidate_tools')}"
        )
        figure.tight_layout()
        plt.show()
        return figure

    @staticmethod
    def _decision_panel(axis, trace):
        evidence, plan = trace.evidence, trace.plan
        lines = [
            f"BRANCH: {plan.branch}", plan.reason, "",
            f"vessels fundus/OCT: {evidence.fixed_vessel_pixels:,} / {evidence.moving_vessel_pixels:,}",
            f"vessels adequate: {evidence.vessels_adequate}",
            f"fundus tools: {[item.class_name for item in evidence.fixed_tools]}",
            f"OCT tools: {[item.class_name for item in evidence.moving_tools]}",
            f"exact tool: {evidence.exact_tool_class}",
            f"bilateral: {evidence.bilateral_classes}",
            f"active: {plan.active_classes}",
        ]
        axis.text(.02, .98, "\n".join(lines), va="top", family="monospace", fontsize=10)

    @staticmethod
    def _crop(axis, result):
        if result.correspondences is None:
            return
        report = result.correspondences.diagnostics.get("fundus_tool_tip_crop", {})
        if not report.get("applied"):
            return
        x0, y0, x1, y1 = report["crop_xyxy_full"]
        tip_x, tip_y = report["tip_xy_full"]
        entry_x, entry_y = report["entry_xy_full"]
        axis.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="yellow", lw=2)
        axis.scatter([entry_x], [entry_y], c="cyan", s=45, label="peripheral pixel")
        axis.scatter([tip_x], [tip_y], c="red", s=45, label="tip")
        axis.legend(loc="lower right", fontsize=8)

    @staticmethod
    def _matches(axis, fixed, moving, matches, maximum, title):
        height = max(fixed.shape[0], moving.shape[0])
        offset = fixed.shape[1]
        canvas = np.zeros((height, offset + moving.shape[1]), np.float32)
        canvas[:fixed.shape[0], :offset] = fixed
        canvas[:moving.shape[0], offset:] = moving
        axis.imshow(canvas, cmap="gray")
        axis.set_title(f"{title} · n={0 if matches is None else len(matches.confidence)}")
        if matches is None:
            return
        order = np.argsort(matches.confidence)[::-1][:maximum]
        for index in order:
            first, second = matches.points_fixed[index], matches.points_moving[index]
            axis.plot((first[0], second[0] + offset), (first[1], second[1]), lw=.5, alpha=.35)

    @staticmethod
    def _warp_panel(axis, fixed, moving, result):
        warped = cv2.warpPerspective(moving, result.homography, (fixed.shape[1], fixed.shape[0]))
        overlay = np.zeros((*fixed.shape, 3), np.float32)
        overlay[..., 0], overlay[..., 1] = warped, fixed
        axis.imshow(np.clip(overlay, 0, 1))
        initial_dice = None if result.initial is None else result.initial.diagnostics.get("mean_dice_after")
        final = result.candidates[-1].diagnostics.get("mean_dice_after") if result.candidates else None
        axis.set_title(f"Final warp · initial Dice={initial_dice} · refined Dice={final}")
