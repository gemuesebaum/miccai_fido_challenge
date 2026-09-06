"""Vessel-first, evidence-driven mask registration with an inspectable trace."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from fido_pipeline.registration import (
    CorrespondencePointHomographyRefiner, SimilarityCorrespondenceHomographyRefiner,
)

from .models import MaskPair, MaskRegistrationResult
from .pipeline import MaskRegistrationPipeline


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
    """One resolved scenario: which classes to match and how to match them.

    A snapshot produced by a ``RegistrationBranch`` for one case's evidence --
    everything downstream (``_strategy_pair``, ``_pipeline_for``, ``register``)
    reads only this, never a branch object or a hardcoded branch-name string,
    so adding a new branch class never requires touching that code.
    """

    branch: str
    active_classes: tuple[str, ...]
    generic_tool_class: bool = False
    reason: str = ""
    # True for a tight, single-tool "rescue" match: strict same-class/
    # radius-0 endpoint filtering (baked into the branch's own pipeline) and
    # active_class_indices restricted to just the tool class(es) during
    # matching (see RuleBasedMaskRegistrationPipeline._matching_pair).
    matching_only: bool = False
    # True: this branch is eligible for RuleBasedMaskRegistrationPipeline's
    # separate follow-up bilateral refinement pass (refine_tool_only/
    # follow_up_refiner) after a successful initial fit.
    supports_followup_refinement: bool = False
    # Forces the tip-crop (if this branch's pipeline has one) to center on
    # this specific tool class, regardless of how many tool classes are
    # simultaneously active -- e.g. a resolved forceps/cannula pairing that
    # should anchor the crop even though a separate, unresolved tool blob
    # elsewhere keeps the overall scene multi-tool. None (default): infer
    # from active_classes as before (only when exactly one tool class is
    # active at all).
    explicit_tip_class: str | None = None


class RegistrationBranch(ABC):
    """One scenario in the decision tree: detect it, adjust the mask, then
    register with this branch's own, fully pre-built ``MaskRegistrationPipeline``.

    Concrete branches implement ``matches``/``reason``/``active_classes``; the
    crop, correspondence filters, and refiner that used to be reconstructed
    per-call from scalar knobs now simply live on whatever ``pipeline`` this
    branch was constructed with -- inspect or replace
    ``branch.pipeline.recipe.<field>`` directly. Two branches that need
    identical matching behavior (e.g. ``tool_only``/``generic_tool_fallback``)
    can be handed the very same ``MaskRegistrationPipeline`` instance; two
    that differ only in, say, crop shape can share every other object
    (matcher, representation, refiner, filters) and differ only in their
    ``correspondence_provider``. Swap the ordered branch list on
    ``VesselFirstRegistrationPolicy`` to add, remove, or replace a scenario
    without touching anything else.
    """

    name: str
    generic_tool_class: bool = False
    matching_only: bool = False
    supports_followup_refinement: bool = False

    def __init__(self, pipeline: MaskRegistrationPipeline | None = None) -> None:
        # None only for a branch that never reaches registration itself
        # (FailureBranch stops the pipeline before any pipeline is used).
        self.pipeline = pipeline

    @abstractmethod
    def matches(self, evidence: "RegistrationEvidence") -> bool:
        """Does this scenario apply? Branches are tried in list order, first
        match wins -- a branch's own check need not exclude cases already
        handled by an earlier branch in the list."""

    @abstractmethod
    def reason(self, evidence: "RegistrationEvidence") -> str:
        """Human-readable explanation, shown in the trace."""

    @abstractmethod
    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        """Which semantic classes are matched for this scenario."""

    def tip_class(self, evidence: "RegistrationEvidence") -> str | None:
        """Override to force the tip crop to center on a specific resolved
        tool class regardless of how many tool classes are simultaneously
        active. None (default): let _strategy_pair infer it the usual way."""
        return None

    def plan(self, evidence: "RegistrationEvidence") -> RegistrationPlan:
        return RegistrationPlan(
            branch=self.name,
            active_classes=self.active_classes(evidence),
            generic_tool_class=self.generic_tool_class,
            reason=self.reason(evidence),
            matching_only=self.matching_only,
            supports_followup_refinement=self.supports_followup_refinement,
            explicit_tip_class=self.tip_class(evidence),
        )


def _paired_tool_class(evidence: "RegistrationEvidence") -> str | None:
    """Resolve a 1:1 forceps/cannula pairing across both images, ignoring
    endoilluminator and ignoring how many OTHER tool blobs exist overall --
    a distinct, narrower question from evidence.exact_tool_class (which
    considers every TOOL_CLASSES member and requires the whole scene to be
    unambiguous). A scene can have >=2 tool components overall (multi-tool
    ambiguity by the stricter definition) while still having exactly one
    forceps and one cannula that clearly pair up."""
    fixed = tuple(blob for blob in evidence.fixed_tools if blob.class_name in ("forceps", "cannula"))
    moving = tuple(blob for blob in evidence.moving_tools if blob.class_name in ("forceps", "cannula"))
    if len(fixed) == 1 and len(moving) == 1 and fixed[0].class_name == moving[0].class_name:
        return fixed[0].class_name
    return None


class MultiToolPairedVesselBranch(RegistrationBranch):
    """>=2 tool components discovered overall, but a forceps/cannula pair is
    still resolvable 1:1 across both images, AND bilateral vessels are
    adequate.

    Overall tool identity stays ambiguous (there IS a second, unresolved
    blob somewhere), but the forceps/cannula pairing alone is clean enough
    to anchor a tip crop on, and reliable vessel evidence is worth
    refining against regardless of that other ambiguity.
    """

    name = "multi_tool_paired_vessel"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        multi_tool = len(evidence.fixed_tools) > 1 or len(evidence.moving_tools) > 1
        return multi_tool and evidence.vessels_adequate and _paired_tool_class(evidence) is not None

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return (
            f"{len(evidence.fixed_tools)} fundus / {len(evidence.moving_tools)} OCT tool "
            "components, but forceps/cannula pair 1:1 and bilateral vessels are adequate "
            "-- cropping on the paired tool, refining with Dice"
        )

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return evidence.bilateral_classes

    def tip_class(self, evidence: "RegistrationEvidence") -> str | None:
        return _paired_tool_class(evidence)


class MultiToolPairedBranch(RegistrationBranch):
    """Same resolvable forceps/cannula pairing as ``MultiToolPairedVesselBranch``,
    but bilateral vessels are NOT adequate: still crop on the paired tool,
    but no refinement (mirrors the tool-only rescue's caution about
    refining a fit anchored on a single small instrument mask).
    """

    name = "multi_tool_paired"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        multi_tool = len(evidence.fixed_tools) > 1 or len(evidence.moving_tools) > 1
        return multi_tool and not evidence.vessels_adequate and _paired_tool_class(evidence) is not None

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return (
            f"{len(evidence.fixed_tools)} fundus / {len(evidence.moving_tools)} OCT tool "
            "components, but forceps/cannula pair 1:1 -- cropping on the paired tool, "
            "no adequate bilateral vessels to refine against"
        )

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return evidence.bilateral_classes

    def tip_class(self, evidence: "RegistrationEvidence") -> str | None:
        return _paired_tool_class(evidence)


class MultiToolAmbiguousVesselBranch(RegistrationBranch):
    """>=2 tool components, no resolvable forceps/cannula pairing either,
    but bilateral vessels are adequate: no crop (nothing safe to anchor
    one on), but still refine -- the vessel evidence is trustworthy on its
    own regardless of tool ambiguity.
    """

    name = "multi_tool_ambiguous_vessel"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        multi_tool = len(evidence.fixed_tools) > 1 or len(evidence.moving_tools) > 1
        return (
            multi_tool and bool(evidence.bilateral_classes)
            and evidence.vessels_adequate and _paired_tool_class(evidence) is None
        )

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return (
            f"{len(evidence.fixed_tools)} fundus / {len(evidence.moving_tools)} OCT tool "
            "components with no resolvable forceps/cannula pairing, but bilateral vessels "
            "are adequate -- matching every bilateral class without a crop, refining with Dice"
        )

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return evidence.bilateral_classes


class MultiToolAmbiguousBranch(RegistrationBranch):
    """>=2 tool components discovered in either image, no resolvable
    forceps/cannula pairing, and no adequate bilateral vessels either.

    Identity is genuinely ambiguous and there is nothing else trustworthy
    to anchor on, so rather than guess a crop or an identity, this matches
    every bilaterally-present class at once with no crop and no
    refinement: the original safe, unopinionated fallback. Checked among
    the first branches, since ambiguous tool evidence is risky regardless
    of what else is present.
    """

    name = "multi_tool_ambiguous"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        multi_tool = len(evidence.fixed_tools) > 1 or len(evidence.moving_tools) > 1
        return (
            multi_tool and bool(evidence.bilateral_classes)
            and not evidence.vessels_adequate and _paired_tool_class(evidence) is None
        )

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return (
            f"{len(evidence.fixed_tools)} fundus / {len(evidence.moving_tools)} OCT tool "
            "components with no resolvable forceps/cannula pairing and no adequate bilateral "
            "vessels -- matching every bilateral class without a crop or refinement"
        )

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return evidence.bilateral_classes


class ToolGuidedVesselBranch(RegistrationBranch):
    """Adequate bilateral vessels + one unambiguous shared tool: crop + normal refinement."""

    name = "tool_guided_vessel"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        return evidence.vessels_adequate and evidence.exact_tool_class is not None

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return "adequate bilateral vessels and one unambiguous shared tool"

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        ilm = ("ilm",) if "ilm" in evidence.bilateral_classes else ()
        return ("vessels", *ilm, evidence.exact_tool_class)


class VesselPrimaryBranch(RegistrationBranch):
    """Adequate bilateral vessels, no clean tool."""

    name = "vessel_primary"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        # Only reached when ToolGuidedVesselBranch didn't match, i.e.
        # exact_tool_class is None here -- see RegistrationBranch.matches.
        return evidence.vessels_adequate

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return "adequate bilateral vessels; tool absent, conflicting, or ambiguous"

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        ilm = ("ilm",) if "ilm" in evidence.bilateral_classes else ()
        return ("vessels", *ilm)


class ToolIlmGuidedBranch(RegistrationBranch):
    """Insufficient vessels, but one unambiguous shared tool AND bilateral ILM.

    Both are matched together -- not a tool-only restricted match: the tip
    crop is expanded to fully contain the bilateral ILM extent, and normal
    refinement runs, same as ToolGuidedVesselBranch.
    """

    name = "tool_ilm_guided"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        return (
            not evidence.vessels_adequate and evidence.exact_tool_class is not None
            and "ilm" in evidence.bilateral_classes
        )

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return (
            "insufficient vessel evidence; one unambiguous shared tool and bilateral ILM "
            "-- matching both, crop expanded to contain ILM"
        )

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return ("ilm", evidence.exact_tool_class)


class ToolOnlyBranch(RegistrationBranch):
    """Insufficient vessels, one unambiguous shared tool, no bilateral ILM.

    Tight tip crop, strict same-class matching, no refinement on the initial
    fit by default (see RuleBasedMaskRegistrationPipeline.refine_tool_only).
    """

    name = "tool_only"
    matching_only = True
    supports_followup_refinement = True

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        # Only reached when ToolIlmGuidedBranch didn't match, i.e. ILM is not
        # bilaterally present here -- see RegistrationBranch.matches.
        return not evidence.vessels_adequate and evidence.exact_tool_class is not None

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return "insufficient vessel evidence; one unambiguous shared tool, no bilateral ILM"

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return (evidence.exact_tool_class,)


class GenericToolFallbackBranch(RegistrationBranch):
    """Insufficient vessels; one tool component in each image, but the
    predicted class disagrees between them."""

    name = "generic_tool_fallback"
    generic_tool_class = True
    matching_only = True
    supports_followup_refinement = True

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        return not evidence.vessels_adequate and evidence.generic_tool_pair

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return "insufficient vessels; one tool in each image but predicted classes disagree"

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        ilm = ("ilm",) if "ilm" in evidence.bilateral_classes else ()
        return (*ilm, "forceps")


class FailureBranch(RegistrationBranch):
    """Last resort: neither adequate bilateral vessels nor an unambiguous
    tool pair. No registration is attempted."""

    name = "failure"

    def matches(self, evidence: "RegistrationEvidence") -> bool:
        return True

    def reason(self, evidence: "RegistrationEvidence") -> str:
        return "neither adequate bilateral vessels nor an unambiguous tool pair"

    def active_classes(self, evidence: "RegistrationEvidence") -> tuple[str, ...]:
        return ("ilm",) if "ilm" in evidence.bilateral_classes else ()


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
    """Try each branch, IN ORDER, until one's ``matches`` fires.

    Recommended precedence: MultiToolFallback, ToolGuidedVessel,
    VesselPrimary, ToolIlmGuided, ToolOnly, GenericToolFallback, Failure
    (always matches, so it must stay last). Each branch must already carry
    its own pre-built ``MaskRegistrationPipeline`` (see
    ``deployment.pipeline_recipe.default_registration_branches`` for the
    tuned default set, or build your own) -- nothing here constructs a
    pipeline on your behalf, so it is always visible which objects
    ``choose()`` will hand off to.
    """

    def __init__(self, branches: Sequence[RegistrationBranch]) -> None:
        self.branches = tuple(branches)

    def choose(self, evidence: RegistrationEvidence) -> RegistrationPlan:
        for branch in self.branches:
            if branch.matches(evidence):
                return branch.plan(evidence)
        raise RuntimeError(
            "no registration branch matched this evidence -- the branch list "
            "must end with one whose matches() always returns True"
        )


class RuleBasedMaskRegistrationPipeline:
    """Evidence-driven decision tree: every branch owns its own pipeline.

    ``policy`` supplies the ordered ``RegistrationBranch`` list; each branch
    already carries the ``MaskRegistrationPipeline`` it registers with (see
    ``RegistrationBranch``/``VesselFirstRegistrationPolicy``). This class
    only does the evidence -> branch -> mask-shaping bookkeeping shared by
    every scenario, plus the optional cross-cutting follow-up refinement
    pass below -- it builds no pipeline objects itself.
    """

    def __init__(
        self, policy: VesselFirstRegistrationPolicy, *,
        evidence_analyzer: RegistrationEvidenceAnalyzer | None = None,
        verbose: bool = True,
        refine_tool_only: str = "auto",
        follow_up_refiner=None,
    ) -> None:
        self.policy = policy
        self._branches_by_name = {branch.name: branch for branch in policy.branches}
        self.evidence_analyzer = evidence_analyzer or RegistrationEvidenceAnalyzer()
        # The refiner for the SECOND-pass bilateral refinement that can
        # follow a successful tool-only/generic-tool-fallback initial fit
        # (see refine_tool_only below). Explicit and required whenever that
        # pass can run -- no implicit reach into some other branch's own
        # refiner. Accepts either a standard MaskHomographyRefiner
        # (mask-Dice overlap, e.g. ClassAwareDiceRefiner with
        # squareness_weight>0) or a CorrespondencePointHomographyRefiner
        # (fits directly against the same RoMa correspondences that
        # produced the initial homography -- a stronger, lower-noise signal
        # than Dice overlap on a single small instrument mask; dispatched
        # automatically below by type).
        self.follow_up_refiner = follow_up_refiner
        self.verbose = bool(verbose)
        # Controls the SECOND-pass bilateral Dice refinement that can follow
        # a successful tool-only/generic-tool-fallback initial fit (the
        # initial fit itself never gets Dice refinement -- it's a fast RANSAC
        # estimate on a tiny tip-cropped correspondence set, not something
        # Dice's iterative optimizer is meant to run on).
        # "auto" (default): only when ILM happened to be bilaterally present
        #   (the original, narrower behavior).
        # "always": refine whenever the initial tool-only fit succeeded,
        #   regardless of ILM presence -- uses the full (uncropped) strategy
        #   pair, so this can still help even without a bilateral ILM anchor.
        # "never": skip the follow-up refinement outright; the RANSAC/MAGSAC
        #   fit on the cropped tool-only correspondences is the final answer.
        if refine_tool_only not in ("auto", "always", "never"):
            raise ValueError("refine_tool_only must be 'auto', 'always', or 'never'")
        if refine_tool_only != "never" and follow_up_refiner is None:
            raise ValueError(
                "follow_up_refiner is required unless refine_tool_only='never' -- "
                "there is no implicit default refiner to fall back to"
            )
        self.refine_tool_only = refine_tool_only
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
        matching_pair = (
            self._matching_pair(strategy_pair, plan) if plan.matching_only else strategy_pair
        )
        trace.matching_pair = matching_pair
        branch = self._branches_by_name[plan.branch]
        if branch.pipeline is None:
            raise RuntimeError(f"registration branch {plan.branch!r} has no pipeline attached")
        result = branch.pipeline.register(matching_pair)
        # A matching_only initial fit (e.g. tool_only) must see literally
        # only the selected tool. Once that geometric initialization exists,
        # the branch may be eligible for a follow-up bilateral refinement
        # pass -- unless refine_tool_only overrides that gating (see __init__).
        initial_ok = (
            plan.supports_followup_refinement
            and result.initial is not None and result.initial.success
        )
        if self.refine_tool_only == "never":
            refine_tool_initialization = False
        elif self.refine_tool_only == "always":
            refine_tool_initialization = initial_ok
        else:
            refine_tool_initialization = initial_ok and "ilm" in plan.active_classes
        if refine_tool_initialization:
            refiner = self.follow_up_refiner
            if isinstance(refiner, (CorrespondencePointHomographyRefiner, SimilarityCorrespondenceHomographyRefiner)):
                # The SAME correspondences that fit result.initial (via the
                # tool-only pipeline's own homography_estimator), not the
                # bilateral mask -- see CorrespondencePointHomographyRefiner /
                # SimilarityCorrespondenceHomographyRefiner.
                correspondences = result.filtered_correspondences or result.correspondences
                refined = (
                    refiner.refine(result.initial, correspondences)
                    if correspondences is not None and len(correspondences.confidence)
                    else result.initial
                )
            else:
                refined = refiner.refine(strategy_pair, result.initial)
            result.homography = refined.homography
            result.success = refined.success
            result.method = refined.method
            result.processed_pair = strategy_pair
            result.candidates = [refined]
            result.diagnostics["tool_only_matching_then_bilateral_refinement"] = True
        elif plan.supports_followup_refinement:
            result.diagnostics["tool_only_matching_then_bilateral_refinement"] = False
            if self.refine_tool_only == "never":
                reason = "refine_tool_only='never'"
            elif not initial_ok:
                reason = "tool-only homography initialization failed"
            else:
                reason = "tool-only evidence: no bilateral vessels or ILM (refine_tool_only='auto')"
            result.diagnostics["refinement_skipped_reason"] = reason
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
        tip_tool_name = plan.explicit_tip_class or (
            tip_tool_names[0] if len(tip_tool_names) == 1 else None
        )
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
            # Same fallback as `active` above, for the same reason: a
            # branch like generic_tool_fallback (fixed/moving disagree on
            # tool identity, by definition) can legitimately have no
            # consistent active class for its matching pair.
            if match_indices:
                match_fixed = match_pair.fixed[list(match_indices)].max(axis=0)
                match_moving = match_pair.moving[list(match_indices)].max(axis=0)
            else:
                match_fixed = match_pair.fixed.max(axis=0)
                match_moving = match_pair.moving.max(axis=0)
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
