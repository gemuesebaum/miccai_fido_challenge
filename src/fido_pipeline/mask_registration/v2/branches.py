"""The v2 branch set: 3 branches instead of v1's 9, plus one true always-match
fallback -- see this session's own discussion for why the other 6 are gone:

- ``multi_tool_paired_vessel``/``multi_tool_paired``/``multi_tool_ambiguous_vessel``/
  ``multi_tool_ambiguous`` all key off "more than one tool component
  discovered" -- but forceps and cannula co-occur in ZERO of 1214 CF cases
  (measured, not assumed), and the only other way to reach ">1 component"
  was the same-identity-fragmented-into-two-blobs bug that
  ``UnifiedObjectConsistencyProcessor``'s largest-component filtering now
  prevents structurally. Unreachable, not just unlikely -- removed.
- ``tool_ilm_guided`` folded into ``tool_only``: it was always exactly
  "tool_only's own gate (insufficient vessels, one unambiguous shared
  tool), plus ILM happens to also be bilaterally present" -- not a
  different registration strategy, just a wider crop and enabled
  refinement. See ``ToolOnlyBranchV2``.
- ``generic_tool_fallback`` and ``FailureBranch`` are unified into
  ``GenericFallbackBranch`` below: always matches (must stay last), no
  crop, similarity-only fit, no refinement -- an actual attempt instead of
  giving up outright when nothing more specific matched.

``tool_guided_vessel``/``vessel_primary`` are UNCHANGED from v1 -- reused
directly from ``default_registration_branches()`` rather than rebuilt (see
``recipe.py``).
"""

from __future__ import annotations

from ..adaptive import RegistrationBranch, RegistrationEvidence
from ..pipeline import MaskRegistrationPipeline


class ToolOnlyBranchV2(RegistrationBranch):
    """Insufficient vessels, one unambiguous shared tool -- regardless of
    whether ILM is also bilaterally present (v1 split that into a separate
    ``tool_ilm_guided`` branch; here it's the same branch with ILM folded
    into ``active_classes`` and refinement gated by presence). Dispatches
    the actual registration approach per detected tool class -- see
    ``tool_only.py``.
    """

    name = "tool_only"
    matching_only = True
    supports_followup_refinement = True

    def matches(self, evidence: RegistrationEvidence) -> bool:
        return not evidence.vessels_adequate and evidence.exact_tool_class is not None

    def reason(self, evidence: RegistrationEvidence) -> str:
        ilm_note = " and bilateral ILM" if "ilm" in evidence.bilateral_classes else ""
        return f"insufficient vessel evidence; one unambiguous shared tool{ilm_note}"

    def active_classes(self, evidence: RegistrationEvidence) -> tuple[str, ...]:
        ilm = ("ilm",) if "ilm" in evidence.bilateral_classes else ()
        return (*ilm, evidence.exact_tool_class)


class GenericFallbackBranch(RegistrationBranch):
    """Always matches -- must be checked last. No crop (RoMa runs on the
    full frame); similarity-only fit (rotation + uniform scale +
    translation), same rationale as ``tool_only``'s own estimator choice --
    an uncropped, unanchored correspondence set can constrain 4 DOF
    robustly, not the 8 a full homography needs; no refinement.

    ``class_names`` is the full class list (known at recipe-build time),
    used only when there's no bilateral evidence at all -- ``active_classes``
    otherwise can't return anything for RoMa to match on.
    """

    name = "generic_fallback"

    def __init__(self, pipeline: MaskRegistrationPipeline, *, class_names: tuple[str, ...]) -> None:
        super().__init__(pipeline)
        self.class_names = tuple(class_names)

    def matches(self, evidence: RegistrationEvidence) -> bool:
        return True

    def reason(self, evidence: RegistrationEvidence) -> str:
        if evidence.bilateral_classes:
            return (
                f"no other branch matched; using bilateral evidence "
                f"({', '.join(evidence.bilateral_classes)}), uncropped, similarity fit, no refinement"
            )
        return "no bilateral evidence at all; using every predicted class, uncropped, similarity fit, no refinement"

    def active_classes(self, evidence: RegistrationEvidence) -> tuple[str, ...]:
        return evidence.bilateral_classes or self.class_names
