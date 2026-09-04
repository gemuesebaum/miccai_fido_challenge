import numpy as np

from fido_pipeline.mask_registration import (
    FailureBranch, GenericToolFallbackBranch, MaskPair, MultiToolFallbackBranch,
    RegistrationEvidenceAnalyzer, RegistrationPlan, RuleBasedMaskRegistrationPipeline,
    ToolGuidedVesselBranch, ToolIlmGuidedBranch, ToolOnlyBranch, VesselFirstRegistrationPolicy,
    VesselPrimaryBranch,
)


CLASSES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")


def policy():
    # These tests only exercise choose()/plan(), never register(), so bare
    # branches (pipeline=None) are enough -- no RoMa model needs loading.
    return VesselFirstRegistrationPolicy((
        MultiToolFallbackBranch(), ToolGuidedVesselBranch(), VesselPrimaryBranch(),
        ToolIlmGuidedBranch(), ToolOnlyBranch(), GenericToolFallbackBranch(), FailureBranch(),
    ))


def pair(*, vessels=True, ilm_both=True, fixed_tools=(), moving_tools=()):
    fixed = np.zeros((5, 128, 128), np.float32)
    moving = np.zeros_like(fixed)
    if vessels:
        fixed[0, 30:35, 10:110] = 1
        moving[0, 40:45, 10:110] = 1
    fixed[1, 50:70, 50:70] = 1
    if ilm_both:
        moving[1, 50:70, 50:70] = 1
    for offset, name in enumerate(fixed_tools):
        index = CLASSES.index(name)
        fixed[index, 10 + 35 * offset:25 + 35 * offset, 5:55] = 1
    for offset, name in enumerate(moving_tools):
        index = CLASSES.index(name)
        moving[index, 10 + 35 * offset:25 + 35 * offset, 5:55] = 1
    return MaskPair(fixed, moving, CLASSES, case_id="case")


def analyzer():
    return RegistrationEvidenceAnalyzer(
        minimum_vessel_pixels=100, minimum_tool_pixels=10,
        tool_discovery_dilation_px=4,
    )


def test_unique_shared_tool_guides_vessel_and_keeps_bilateral_ilm():
    evidence = analyzer().analyze(pair(fixed_tools=("forceps",), moving_tools=("forceps",)))
    plan = policy().choose(evidence)
    assert plan.branch == "tool_guided_vessel"
    assert plan.active_classes == ("vessels", "ilm", "forceps")


def test_ambiguous_tools_fall_back_to_multi_tool_match_with_all_bilateral_classes():
    evidence = analyzer().analyze(pair(
        fixed_tools=("forceps", "forceps"), moving_tools=("forceps",),
    ))
    plan = policy().choose(evidence)
    assert len(evidence.fixed_tools) > 1
    assert plan.branch == "multi_tool_fallback"
    assert plan.active_classes == ("vessels", "ilm", "forceps")


def test_same_class_fragments_are_one_semantic_tool_identity():
    evidence = RegistrationEvidenceAnalyzer(
        minimum_vessel_pixels=100, minimum_tool_pixels=10,
        tool_discovery_dilation_px=12,
    ).analyze(pair(
        fixed_tools=("cannula", "cannula"), moving_tools=("cannula",),
    ))
    plan = policy().choose(evidence)
    assert evidence.exact_tool_class == "cannula"
    assert not evidence.tool_ambiguous
    assert plan.branch == "tool_guided_vessel"


def test_ilm_is_removed_only_when_not_bilateral():
    evidence = analyzer().analyze(pair(ilm_both=False))
    plan = policy().choose(evidence)
    assert plan.branch == "vessel_primary"
    assert plan.active_classes == ("vessels",)


def test_class_disagreement_is_only_used_as_last_chance_without_vessels():
    evidence = analyzer().analyze(pair(
        vessels=False, fixed_tools=("forceps",), moving_tools=("cannula",),
    ))
    plan = policy().choose(evidence)
    assert plan.branch == "generic_tool_fallback"
    assert plan.generic_tool_class


def test_tool_only_without_bilateral_ilm_has_no_refinement_evidence():
    evidence = analyzer().analyze(pair(
        vessels=False, ilm_both=False,
        fixed_tools=("cannula",), moving_tools=("cannula",),
    ))
    plan = policy().choose(evidence)
    assert plan.branch == "tool_only"
    assert plan.active_classes == ("cannula",)


def test_non_bilateral_cf_tool_hallucinations_do_not_block_tool_ilm_match():
    # ilm_both defaults True, so this exact-tool-plus-insufficient-vessels
    # case routes to tool_ilm_guided, not tool_only (see
    # test_tool_only_fires_without_bilateral_ilm below for the ilm_both=False
    # case that does still reach tool_only).
    evidence = analyzer().analyze(pair(
        vessels=False,
        fixed_tools=("cannula", "forceps", "endoilluminator"),
        moving_tools=("cannula",),
    ))
    plan = policy().choose(evidence)
    assert tuple(blob.class_name for blob in evidence.fixed_tools) == ("cannula",)
    assert tuple(blob.class_name for blob in evidence.moving_tools) == ("cannula",)
    assert plan.branch == "tool_ilm_guided"
    assert plan.active_classes == ("ilm", "cannula")
    assert not plan.matching_only


def test_tool_only_fires_without_bilateral_ilm():
    evidence = analyzer().analyze(pair(
        vessels=False, ilm_both=False,
        fixed_tools=("cannula", "forceps", "endoilluminator"),
        moving_tools=("cannula",),
    ))
    plan = policy().choose(evidence)
    assert plan.branch == "tool_only"
    assert plan.active_classes == ("cannula",)
    assert plan.matching_only
    assert plan.supports_followup_refinement


def test_no_evidence_is_an_explicit_failure():
    evidence = analyzer().analyze(pair(vessels=False, ilm_both=False))
    plan = policy().choose(evidence)
    assert plan.branch == "failure"


def test_tool_cleanup_removes_small_speckle_but_keeps_fragmented_tool():
    detector = RegistrationEvidenceAnalyzer(
        minimum_tool_pixels=50, tool_discovery_dilation_px=4,
    )
    mask = np.zeros((128, 128), np.float32)
    mask[30:38, 20:45] = 1       # 200 px fragment
    mask[30:38, 49:74] = 1       # nearby 200 px fragment
    mask[2:5, 2:5] = 1           # isolated 9 px noise
    cleaned = detector.clean_tool_mask(mask)
    assert cleaned[2:5, 2:5].sum() == 0
    assert cleaned[30:38].sum() == 400


def test_tool_only_matching_excludes_bilateral_ilm_from_roma_input():
    source = pair(vessels=False, fixed_tools=("cannula",), moving_tools=("cannula",))
    source = source.updated(metadata={"active_class_indices": (1, 4)})
    plan = RegistrationPlan("tool_only", ("ilm", "cannula"), matching_only=True)
    matching = RuleBasedMaskRegistrationPipeline._matching_pair(source, plan)
    assert tuple(source.class_names[index] for index in matching.active_class_indices) == ("cannula",)
    assert matching.metadata["refinement_active_classes"] == ("ilm", "cannula")


def test_tool_exclusivity_removes_cannula_overlap_owned_by_endoilluminator():
    source = pair(vessels=False)
    fixed = source.fixed.copy()
    moving = source.moving.copy()
    cannula = CLASSES.index("cannula")
    endo = CLASSES.index("endoilluminator")
    fixed[cannula, 10:20, 10:20] = .7
    fixed[endo, 10:20, 10:20] = .9
    moving[cannula, 30:40, 30:40] = .8
    source = source.updated(fixed=fixed, moving=moving)
    pipeline = object.__new__(RuleBasedMaskRegistrationPipeline)
    pipeline.evidence_analyzer = analyzer()
    exclusive = pipeline._enforce_tool_exclusivity(source)
    assert np.count_nonzero(exclusive.fixed[cannula]) == 0
    assert np.count_nonzero(exclusive.fixed[endo]) == 100
    assert np.count_nonzero(exclusive.moving[cannula]) == 100
