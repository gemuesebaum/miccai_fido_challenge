#!/usr/bin/env python3
"""Forceps-only registration benchmark: three arms on the SAME stratified
sample of forceps-only cases (forceps present, no cannula/endoilluminator --
mirrors ``ForcepsRegistrationAnalyzer.case_ids(tool_only=True)``'s own
filter), drawn proportionally across every scenario that has one.

Arm A -- ``tool_only_roma``: the v2 pipeline's (notebook 42) default
``tool_only`` behavior forced on every case regardless of vessel evidence --
heuristic CF tip-crop -> RoMa v2 -> similarity-transform fit, no refinement
(``RomaSimilarityToolOnlyStrategy``, the SAME object
``ToolOnlyDispatchPipeline.default`` uses for any non-cannula tool). The v2
preprocessing chain (endoilluminator removal, unified object consistency,
per-class bilateral presence) still runs first; only the ADAPTIVE BRANCH
SELECTION is bypassed, forced straight to this one strategy on a
forceps-only mask -- exactly the same "isolate one branch" pattern this
session's earlier cannula tool_only-vs-keypoint-ray benchmark used.

Arm B -- ``tip_mean_or_side_mean``: notebook 43's forceps pipeline
(whole-mask PCA axis, ±rotation-wiggle precision/recall registrar),
resolving to ``tip_mean`` when both modalities have exactly two predicted
tips, else ``mask_side_mean`` (the left/right-side-average fix for
``mask_extreme``'s single-point failure mode).

Arm C -- ``always_side_mean``: the SAME notebook 43 pipeline, but always
resolving to ``mask_side_mean`` regardless of tip-prediction availability.

Arms B and C share one ``precompute()`` per case (segmentation + keypoint
extraction only runs once); the axis/direction estimation is identical
across every arm and every strategy within B/C -- only which anchor point
is used to pin translation differs. rotation_range_deg/tversky_beta are
read from the CLI defaults below, copied verbatim from notebook 43's own
current configuration cell.

Usage:
    python scripts/benchmark_forceps_correspondence_strategies.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/forceps_correspondence_strategies/<run_id>
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace as dataclass_replace
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.keypoint_registration import forceps
from fido_pipeline.mask_registration import MaskPair
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2
from fido_pipeline.training import load_tool_keypoint_records

# Copied verbatim from notebook 43's own current configuration cell.
ROTATION_RANGE_DEG = 20.0
PRECISION_RECALL_BETA = 0.25
FORCEPS_MASK_THRESHOLD = 0.5
# A case "succeeds" iff its mean corner error is at or below this threshold
# (the FIDO Task-2 pass@20 convention) -- NOT merely "the pipeline didn't
# raise/return failure=True", which is what the ``success`` field alone
# means and why every arm's earlier success_rate showed a meaningless 1.00.
SUCCESS_ERROR_THRESHOLD_PX = 20.0


def forceps_only_case_ids(keypoints_path: str | Path) -> dict[str, tuple[str, ...]]:
    """Mirrors ``ForcepsRegistrationAnalyzer.case_ids(tool_only=True)``'s own
    filter -- forceps present, no cannula/endoilluminator -- applied across
    every scenario instead of one."""
    records = load_tool_keypoint_records(keypoints_path)
    by_scenario: dict[str, list[str]] = defaultdict(list)
    for case_id, record in records.items():
        tools = record.get("tools", {})
        if "forceps" not in tools:
            continue
        if any(name in tools for name in ("cannula", "endoilluminator")):
            continue
        by_scenario[record["scenario"]].append(case_id)
    return {scenario: tuple(sorted(ids)) for scenario, ids in by_scenario.items()}


def stratified_sample(by_scenario: dict[str, tuple[str, ...]], target_size: int, seed: int) -> tuple[tuple[str, ...], dict]:
    """Largest-remainder proportional sampling across scenarios -- same
    method ``CannulaCohortSampler`` uses for the cannula population."""
    total_available = sum(len(ids) for ids in by_scenario.values())
    if total_available < target_size:
        raise ValueError(f"only {total_available} forceps-only cases available, requested {target_size}")
    scenarios = sorted(by_scenario)
    raw_shares = {scenario: target_size * len(by_scenario[scenario]) / total_available for scenario in scenarios}
    counts = {scenario: int(raw_shares[scenario]) for scenario in scenarios}
    remainder = target_size - sum(counts.values())
    by_fraction = sorted(scenarios, key=lambda scenario: raw_shares[scenario] - counts[scenario], reverse=True)
    for scenario in by_fraction[:remainder]:
        counts[scenario] += 1

    rng = random.Random(seed)
    selected: list[str] = []
    for scenario in scenarios:
        pool = list(by_scenario[scenario])
        rng.shuffle(pool)
        selected.extend(pool[:counts[scenario]])
    rng.shuffle(selected)

    metadata = {
        "seed": seed, "target_size": target_size,
        "population_counts": {scenario: len(ids) for scenario, ids in by_scenario.items()},
        "sampled_counts": counts, "case_count": len(selected),
    }
    return tuple(selected), metadata


def _use_precomputed_oct_projections_v2(pipeline) -> None:
    from benchmark_final_pipeline import use_precomputed_oct_projections

    use_precomputed_oct_projections(pipeline)


def _use_precomputed_oct_projections_forceps(pipeline: forceps.BilateralForcepsRegistrationPipeline) -> None:
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _forceps_only_pair(pair: MaskPair) -> MaskPair:
    """Zero every channel except ``forceps`` -- matches the earlier cannula
    tool_only baseline's own ``cannula_only_mask`` convention, applied AFTER
    the v2 preprocessing chain (endoilluminator removal, object consistency,
    bilateral presence) has already run once on the full multi-class pair."""
    index = pair.class_names.index("forceps")
    fixed = np.zeros_like(pair.fixed)
    fixed[index] = (pair.fixed[index] >= FORCEPS_MASK_THRESHOLD).astype(np.float32)
    moving = np.zeros_like(pair.moving)
    moving[index] = (pair.moving[index] >= FORCEPS_MASK_THRESHOLD).astype(np.float32)
    metadata = {**pair.metadata, "active_class_indices": (index,)}
    return dataclass_replace(pair, fixed=fixed, moving=moving, metadata=metadata)


def _mask_precision_recall(pair: MaskPair, homography: np.ndarray) -> tuple[float, float]:
    """Precision/recall of the forceps-mask overlap achieved by
    ``homography`` (mask-space, OCT->CF) -- computed here because
    ``RomaSimilarityToolOnlyStrategy``'s own homography estimator (RANSAC
    over point correspondences) never scores the resulting overlap the way
    the notebook 43 registrar's Tversky-style score does; this makes the
    two arms' fit QUALITY directly comparable on the same metric."""
    import cv2

    index = pair.class_names.index("forceps")
    fixed_mask = pair.fixed[index] >= FORCEPS_MASK_THRESHOLD
    moving_mask = (pair.moving[index] >= FORCEPS_MASK_THRESHOLD).astype(np.uint8)
    height, width = fixed_mask.shape
    warped = cv2.warpPerspective(moving_mask, homography, (width, height), flags=cv2.INTER_NEAREST) > 0
    true_positive = int(np.logical_and(warped, fixed_mask).sum())
    false_positive = int(np.logical_and(warped, ~fixed_mask).sum())
    false_negative = int(np.logical_and(~warped, fixed_mask).sum())
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    return precision, recall


def _run_tool_only_roma(v2_pipeline, roma_strategy, case) -> dict:
    started = perf_counter()
    fundus = v2_pipeline.fundus_mask_provider.provide(case.microscope_image)
    oct_prediction = v2_pipeline.oct_mask_provider.provide(case.oct_volume)
    pair = MaskPair(
        fixed=fundus.mask.astype(np.float32), moving=oct_prediction.mask.astype(np.float32),
        class_names=fundus.class_names, case_id=case.case_id,
        metadata={"fixed_source_to_mask": fundus.source_to_mask, "moving_source_to_mask": oct_prediction.source_to_mask},
    )
    pair = v2_pipeline.preprocessing.process(pair)
    pair = _forceps_only_pair(pair)
    # Call the underlying MaskRegistrationPipeline directly (NOT
    # roma_strategy.register(), which discards filtered_correspondences) so
    # the correspondences actually fed to the homography estimator are
    # available for the median-confidence diagnostic below.
    result = roma_strategy.pipeline.register(pair)
    record = {"runtime_ms": (perf_counter() - started) * 1000, "method": result.method}

    confidence = None
    if result.filtered_correspondences is not None and len(result.filtered_correspondences.confidence):
        confidence = np.asarray(result.filtered_correspondences.confidence, dtype=np.float64)
    record["roma_correspondence_count"] = int(len(confidence)) if confidence is not None else 0
    record["roma_median_confidence"] = float(np.median(confidence)) if confidence is not None else None

    if not result.success:
        record.update(
            auc=0.0, error_px=None, success=False, failure_reason=result.method,
            roma_precision=None, roma_recall=None,
        )
        return record

    precision, recall = _mask_precision_recall(pair, result.homography)
    record.update(roma_precision=precision, roma_recall=recall)

    homography = np.linalg.inv(fundus.source_to_mask) @ result.homography @ oct_prediction.source_to_mask
    homography = homography / homography[2, 2]
    evaluation = None
    if case.ground_truth is not None:
        evaluation = FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20)).evaluate(
            homography, reference_homography=case.ground_truth,
        )
    if evaluation is None:
        record.update(auc=0.0, error_px=None, success=False, failure_reason="no ground truth")
    else:
        record.update(auc=float(evaluation.fido_auc), error_px=float(evaluation.mean_corner_error_px), success=True)
    return record


def _finalize_record(record: dict) -> dict:
    """Adds ``passed_20px`` -- the pass/fail (success) definition this
    benchmark actually reports on: error at or below
    ``SUCCESS_ERROR_THRESHOLD_PX``. ``success`` stays as-is (did the
    pipeline itself return without failing/raising) -- a real but
    different, and less interesting, notion of "success"."""
    error_px = record.get("error_px")
    record["passed_20px"] = bool(error_px is not None and error_px <= SUCCESS_ERROR_THRESHOLD_PX)
    return record


def _run_forceps_strategy(forceps_pipeline, precomputed, strategy: str) -> dict:
    started = perf_counter()
    result = forceps_pipeline.finish(precomputed, strategy=strategy)
    record = {"runtime_ms": (perf_counter() - started) * 1000, "strategy_used": strategy}
    if not result.success or result.ground_truth_evaluation is None:
        record.update(auc=0.0, error_px=None, success=False, failure_reason=result.failure_reason)
    else:
        evaluation = result.ground_truth_evaluation
        record.update(auc=float(evaluation.fido_auc), error_px=float(evaluation.mean_corner_error_px), success=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"))
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--cohort-size", type=int, default=50)
    parser.add_argument("--cohort-seed", type=int, default=17)
    parser.add_argument("--rotation-range-deg", type=float, default=ROTATION_RANGE_DEG)
    parser.add_argument("--precision-recall-beta", type=float, default=PRECISION_RECALL_BETA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--arms", default="tool_only_roma,tip_mean_or_side_mean,always_side_mean",
        help="Comma-separated subset of tool_only_roma,tip_mean_or_side_mean,always_side_mean to run.",
    )
    args = parser.parse_args()
    requested_arms = tuple(args.arms.split(","))

    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    by_scenario = forceps_only_case_ids(args.keypoints)
    case_ids, cohort_metadata = stratified_sample(by_scenario, args.cohort_size, args.cohort_seed)
    scenario_by_case = {case_id: scenario for scenario, ids in by_scenario.items() for case_id in ids}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(cohort_metadata, indent=2) + "\n")
    print(json.dumps({"cohort": cohort_metadata}, indent=2), flush=True)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    reference_by_id = {reference.case_id: reference for reference in dataset.references}

    need_roma = "tool_only_roma" in requested_arms
    need_forceps = ("tip_mean_or_side_mean" in requested_arms) or ("always_side_mean" in requested_arms)

    v2_pipeline = roma_strategy = None
    if need_roma:
        print("Building v2 pipeline (Arm A source)...", flush=True)
        v2_recipe = PipelineRecipeV2(train_root=args.train_root, roma_repository=args.roma_repository, device=args.device)
        v2_pipeline = build_registration_pipeline_v2(v2_recipe)
        _use_precomputed_oct_projections_v2(v2_pipeline)
        roma_strategy = v2_pipeline.tool_only_dispatch.default

    forceps_pipeline = None
    if need_forceps:
        print("Building forceps notebook-43 pipeline...", flush=True)
        forceps_pipeline = forceps.build_pipeline(
            train_root=args.train_root, roma_repository=args.roma_repository, provider_device=args.device,
            erosion_radius_px=1, anchor_slide_bound_px=0.0,
            rotation_range_deg=args.rotation_range_deg, tversky_beta=args.precision_recall_beta,
            evaluate_against_ground_truth=True,
        )
        _use_precomputed_oct_projections_forceps(forceps_pipeline)

    arms = requested_arms
    records: dict[str, list[dict]] = {arm: [] for arm in arms}

    for index, case_id in enumerate(case_ids, 1):
        reference = reference_by_id[case_id]
        case = dataset.load(reference)
        scenario = scenario_by_case[case_id]

        if "tool_only_roma" in arms:
            try:
                record_a = _run_tool_only_roma(v2_pipeline, roma_strategy, case)
            except Exception as error:  # noqa: BLE001 -- one bad case must not kill the whole run
                record_a = {"auc": 0.0, "error_px": None, "success": False, "failure_reason": repr(error)}
            records["tool_only_roma"].append(_finalize_record({"case_id": case_id, "scenario": scenario, **record_a}))

        if need_forceps:
            try:
                precomputed = forceps_pipeline.precompute(case)
                has_two_tips = all(
                    len(modality.keypoints.candidate_points("tip")) == 2 for modality in (precomputed.cf, precomputed.oct)
                )
                strategy_b = "tip_mean" if has_two_tips else "mask_side_mean"
                record_b = _run_forceps_strategy(forceps_pipeline, precomputed, strategy_b) if "tip_mean_or_side_mean" in arms else None
                record_c = _run_forceps_strategy(forceps_pipeline, precomputed, "mask_side_mean") if "always_side_mean" in arms else None
            except Exception as error:  # noqa: BLE001
                failure = {"auc": 0.0, "error_px": None, "success": False, "failure_reason": repr(error)}
                record_b = failure if "tip_mean_or_side_mean" in arms else None
                record_c = failure if "always_side_mean" in arms else None
            if record_b is not None:
                records["tip_mean_or_side_mean"].append(
                    _finalize_record({"case_id": case_id, "scenario": scenario, **record_b})
                )
            if record_c is not None:
                records["always_side_mean"].append(
                    _finalize_record({"case_id": case_id, "scenario": scenario, **record_c})
                )

        summary_line = " | ".join(f"{arm}={records[arm][-1]['auc']:.3f}" for arm in arms)
        print(f"[{index}/{len(case_ids)}] {case_id} ({scenario}) {summary_line}", flush=True)

    summary = {}
    for arm in arms:
        aucs = [r["auc"] for r in records[arm]]
        errors = [r["error_px"] for r in records[arm] if r["error_px"] is not None]
        arm_summary = {
            "mean_auc": float(np.mean(aucs)) if aucs else 0.0,
            "median_auc": float(np.median(aucs)) if aucs else 0.0,
            # success = error_px <= SUCCESS_ERROR_THRESHOLD_PX (pass@20), NOT
            # "the pipeline didn't crash" -- see _finalize_record.
            "success_rate": float(np.mean([r["passed_20px"] for r in records[arm]])) if records[arm] else 0.0,
            "pipeline_success_rate": float(np.mean([r["success"] for r in records[arm]])) if records[arm] else 0.0,
            "mean_error_px": float(np.mean(errors)) if errors else None,
            "median_error_px": float(np.median(errors)) if errors else None,
            "case_count": len(records[arm]),
        }
        if arm == "tool_only_roma":
            confidences = [r["roma_median_confidence"] for r in records[arm] if r.get("roma_median_confidence") is not None]
            precisions = [r["roma_precision"] for r in records[arm] if r.get("roma_precision") is not None]
            recalls = [r["roma_recall"] for r in records[arm] if r.get("roma_recall") is not None]
            arm_summary.update(
                mean_roma_median_confidence=float(np.mean(confidences)) if confidences else None,
                mean_roma_precision=float(np.mean(precisions)) if precisions else None,
                mean_roma_recall=float(np.mean(recalls)) if recalls else None,
            )
            # Does RoMa's own median-confidence signal predict failure? Two
            # views: a continuous correlation against AUC, and the more
            # directly actionable split -- mean confidence on cases that
            # PASSED (<=20px) vs. cases that FAILED -- which is what a
            # confidence-threshold fallback rule would actually exploit.
            paired = [
                (r["roma_median_confidence"], r["auc"]) for r in records[arm]
                if r.get("roma_median_confidence") is not None
            ]
            if len(paired) >= 2:
                confidence_values, auc_values = map(np.array, zip(*paired))
                if confidence_values.std() > 0 and auc_values.std() > 0:
                    arm_summary["confidence_auc_pearson_r"] = float(np.corrcoef(confidence_values, auc_values)[0, 1])
            passed_confidences = [
                r["roma_median_confidence"] for r in records[arm]
                if r.get("roma_median_confidence") is not None and r["passed_20px"]
            ]
            failed_confidences = [
                r["roma_median_confidence"] for r in records[arm]
                if r.get("roma_median_confidence") is not None and not r["passed_20px"]
            ]
            arm_summary.update(
                mean_roma_median_confidence_when_passed=float(np.mean(passed_confidences)) if passed_confidences else None,
                mean_roma_median_confidence_when_failed=float(np.mean(failed_confidences)) if failed_confidences else None,
            )
        summary[arm] = arm_summary
    result = {
        "cohort": cohort_metadata,
        "configuration": {
            "rotation_range_deg": args.rotation_range_deg, "precision_recall_beta": args.precision_recall_beta,
            "arms": list(arms),
        },
        "summary": summary,
        "cases": records,
    }
    (args.output / "forceps_correspondence_strategies.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    print("\n[SUMMARY]")
    for arm in arms:
        stats = summary[arm]
        extra = ""
        if arm == "tool_only_roma":
            extra = (
                f" | median_confidence={stats.get('mean_roma_median_confidence')} "
                f"precision={stats.get('mean_roma_precision')} recall={stats.get('mean_roma_recall')} "
                f"confidence~auc_r={stats.get('confidence_auc_pearson_r')} "
                f"confidence_when_passed={stats.get('mean_roma_median_confidence_when_passed')} "
                f"confidence_when_failed={stats.get('mean_roma_median_confidence_when_failed')}"
            )
        print(
            f"  {arm:<24} mean_auc={stats['mean_auc']:.3f} median_auc={stats['median_auc']:.3f} "
            f"success_rate={stats['success_rate']:.2f} mean_error_px={stats['mean_error_px']}{extra}"
        )


if __name__ == "__main__":
    main()
