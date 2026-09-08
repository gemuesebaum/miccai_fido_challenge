#!/usr/bin/env python3
"""Fixed-configuration cannula registration benchmark: Arm A (notebook 30's
`tool_only` branch, cannula-only masked, standard production settings) vs.
Arm B (notebook 40's keypoint-ray pipeline, `keypoint_registration.cannula`,
run with zero deviation from what `cannula.build_pipeline()` itself
assembles -- tip correction, rotation freedom, and precision/recall scoring
are not knobs here, they're fixed facts about how cannula registration works).

Both arms run on the SAME stratified cannula-only cohort
(`CannulaCohortSampler` -- cannula present, forceps absent, GT tip in both
CF/OCT, sampled proportionally across every scenario that has any:
empirically Scenario_02/05/08/10, not just one) and use the same underlying
tool-mask ensemble segmentation (`production_ensemble_01`, task
`tools_no_ilm`), so any gap between arms is attributable to the registration
approach, not segmentation quality. Vessel presence is NOT filtered -- only
the mask fed to registration is restricted to the cannula channel.

Unlike `cannula_registration_hpo.py`, this is NOT an Optuna sweep -- Arm B
runs with one fixed, hand-picked configuration, evaluated once per case,
meant as a quick, cheap, background-runnable A/B check rather than a
multi-hundred-trial search.

Usage:
    python scripts/cannula_tool_only_vs_keypoint_benchmark.py \\
        --raw data/raw --train-root outputs/training \\
        --keypoints data/processed/tool_keypoints_v1/tool_keypoints.jsonl \\
        --fundus-vessels <3 split dirs> --fundus-tools <3 split dirs> \\
        --oct-vessels <3 split dirs> --oct-tools <3 split dirs> \\
        --precompute-cache-dir /local/nvme/$USER/cannula_precompute_cache \\
        --probability-cache-dir /local/nvme/$USER/cannula_probability_cache \\
        --output outputs/cannula_tool_only_vs_keypoint_benchmark/<run_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.benchmarking import CannulaCohortSampler, CannulaToolOnlyBaseline, EnsembleProbabilityCache
from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.keypoint_registration import PrecomputedCaseCache, cannula


def _use_precomputed_oct_projections_for_cannula(pipeline) -> None:
    """Same swap as ``cannula_registration_hpo.py``'s own private helper of
    the same purpose, duplicated (not imported) since that module keeps it
    private and this script is meant to run standalone. Retargets the
    cannula OCT ``EnsembleToolSegmenter``'s underlying specialist(s) to
    consume an already-projected (3,H,W) mean/std/max bank instead of a raw
    OCT volume -- needed once raw OCT volumes are pruned on remote after
    their projections are cached (see ``scripts/cache_oct_projections_and_prune.py``).
    """
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _run_arm_a(args, case_ids: tuple[str, ...]) -> dict:
    # Lazy imports: pull in the full production ensemble/RoMa stack, only
    # needed once this function actually runs.
    from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections

    from fido_pipeline.deployment import SegmenterEnsembleSpec, SegmenterSpec, default_fido_pipeline_recipe

    def ensemble(paths: list[Path]) -> SegmenterEnsembleSpec:
        return SegmenterEnsembleSpec(tuple(
            SegmenterSpec(run=path, checkpoint=args.checkpoint, threshold=args.threshold) for path in paths
        ))

    recipe = default_fido_pipeline_recipe(
        "cannula_tool_only_vs_keypoint__arm_a",
        cf_vessel_ilm=ensemble(args.fundus_vessels), cf_tools=ensemble(args.fundus_tools),
        oct_vessel_ilm=ensemble(args.oct_vessels), oct_tools=ensemble(args.oct_tools),
        roma_repository=args.roma_repository, device=args.device,
    )
    # recipe.tool_only is the SAME ToolOnlyBranch default_fido_pipeline_recipe
    # wires into production -- every knob left at its shipped default,
    # deliberately never tuned here (see CannulaToolOnlyBaseline's docstring).
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)

    probability_cache = EnsembleProbabilityCache(pipeline, dataset, args.probability_cache_dir)
    cached_cases = probability_cache.materialize(case_ids)

    baseline = CannulaToolOnlyBaseline(
        tool_only_branch=recipe.tool_only, output=args.output / "arm_a_tool_only",
        evaluator=FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20)),
    )
    result = baseline.run(cached_cases)
    print(f"[ARM A] tool_only mean AUC={result['mean_auc']:.3f} success_rate={result['success_rate']:.2f}", flush=True)
    return result


def _run_arm_b(args, case_ids: tuple[str, ...]) -> dict:
    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    # cannula.build_pipeline() now always assembles the fixed cannula
    # standard (tip correction 2.0px, rotation freedom +/-5deg, precision/
    # recall beta=0.25, scale bounds (0.1, 3.0)) -- no overrides needed or
    # accepted here; run with zero deviation from what the module builds.
    pipeline = cannula.build_pipeline(
        train_root=args.train_root, roma_repository=args.roma_repository, provider_device=args.device,
        evaluate_against_ground_truth=True,
    )
    _use_precomputed_oct_projections_for_cannula(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    precomputed_cases = PrecomputedCaseCache(pipeline, dataset, args.precompute_cache_dir).materialize(case_ids)

    records = []
    for index, precomputed in enumerate(precomputed_cases, 1):
        started = perf_counter()
        result = pipeline.finish(precomputed)
        record = {"case_id": precomputed.case_id}
        if not result.success or result.ground_truth_evaluation is None:
            record.update(auc=0.0, error_px=None, success=False, failure_reason=result.failure_reason)
        else:
            evaluation = result.ground_truth_evaluation
            record.update(
                auc=float(evaluation.fido_auc), error_px=float(evaluation.mean_corner_error_px), success=True,
                runtime_ms=(perf_counter() - started) * 1000,
            )
        records.append(record)
        print(f"[ARM B] {index}/{len(precomputed_cases)} {precomputed.case_id} auc={record['auc']:.3f}", flush=True)

    summary = {
        "mean_auc": float(np.mean([r["auc"] for r in records])) if records else 0.0,
        "success_rate": float(np.mean([r["success"] for r in records])) if records else 0.0,
        "case_count": len(records), "cases": records,
        "configuration": {
            "tip_correction_radius_px": cannula.TIP_CORRECTION_RADIUS_PX,
            "rotation_range_deg": cannula.ROTATION_RANGE_DEG,
            "precision_recall_beta": cannula.PRECISION_RECALL_BETA,
            "scale_search_bounds": list(cannula.SCALE_SEARCH_BOUNDS),
        },
    }
    output_dir = args.output / "arm_b_keypoint_ray"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[ARM B] mean AUC={summary['mean_auc']:.3f} success_rate={summary['success_rate']:.2f}", flush=True)
    return summary


def _compare(arm_a: dict, arm_b: dict, case_ids: tuple[str, ...], keypoints_path: Path) -> dict:
    from fido_pipeline.training import load_tool_keypoint_records

    records = load_tool_keypoint_records(keypoints_path)
    scenario_by_case = {case_id: records[case_id]["scenario"] for case_id in case_ids if case_id in records}

    arm_a_by_case = {row["case_id"]: row for row in arm_a["cases"]}
    arm_b_by_case = {row["case_id"]: row for row in arm_b["cases"]}
    # "Adjusted" = the fallback policy actually worth shipping: use Arm B
    # (keypoint-ray) whenever it succeeds, fall back to Arm A (tool_only/RoMa)
    # for that SAME case whenever Arm B fails -- ToolKeypointRegistrationPipeline
    # only ever fails via a tip-definition failure on CF and/or OCT (see
    # pipeline.py's finish()), i.e. exactly "tip prediction missing", so
    # b["success"] is already the right fallback trigger with no new pipeline
    # code needed to evaluate the policy.
    paired = []
    for case_id in case_ids:
        a = arm_a_by_case.get(case_id)
        b = arm_b_by_case.get(case_id)
        if a is None or b is None:
            continue
        b_succeeded = bool(b.get("success"))
        adjusted_auc = b["auc"] if b_succeeded else a["auc"]
        adjusted_error_px = b.get("error_px") if b_succeeded else a.get("error_px")
        paired.append({
            "case_id": case_id, "scenario": scenario_by_case.get(case_id, a.get("scenario")),
            "arm_a_auc": a["auc"], "arm_a_error_px": a.get("error_px"),
            "arm_b_auc": b["auc"], "arm_b_error_px": b.get("error_px"), "arm_b_succeeded": b_succeeded,
            "adjusted_auc": adjusted_auc, "adjusted_error_px": adjusted_error_px,
            "adjusted_source": "arm_b" if b_succeeded else "arm_a_fallback",
        })

    wins_b = sum(1 for row in paired if row["arm_b_auc"] > row["arm_a_auc"])
    wins_a = sum(1 for row in paired if row["arm_a_auc"] > row["arm_b_auc"])
    ties = len(paired) - wins_a - wins_b
    wins_adjusted = sum(1 for row in paired if row["adjusted_auc"] > row["arm_a_auc"])
    loses_adjusted = sum(1 for row in paired if row["arm_a_auc"] > row["adjusted_auc"])
    fallback_count = sum(1 for row in paired if row["adjusted_source"] == "arm_a_fallback")
    return {
        "paired_case_count": len(paired), "wins_arm_a": wins_a, "wins_arm_b": wins_b, "ties": ties,
        "mean_auc_arm_a": float(np.mean([r["arm_a_auc"] for r in paired])) if paired else 0.0,
        "mean_auc_arm_b": float(np.mean([r["arm_b_auc"] for r in paired])) if paired else 0.0,
        "mean_auc_adjusted": float(np.mean([r["adjusted_auc"] for r in paired])) if paired else 0.0,
        "wins_adjusted_vs_arm_a": wins_adjusted, "loses_adjusted_vs_arm_a": loses_adjusted,
        "fallback_to_arm_a_count": fallback_count,
        "fallback_to_arm_a_rate": float(fallback_count / len(paired)) if paired else 0.0,
        "cases": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--train-root", type=Path, required=True, help="Both arms' checkpoints live under this root.")
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cohort-size", type=int, default=50)
    parser.add_argument("--cohort-seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True, help="Permanent result directory.")

    parser.add_argument(
        "--precompute-cache-dir", type=Path, required=True,
        help="Arm B (keypoint-ray) segmentation+keypoint cache -- point at local SSD, not network home.",
    )
    parser.add_argument(
        "--probability-cache-dir", type=Path, required=True,
        help="Arm A (tool_only) ensemble probability cache -- point at local SSD, not network home.",
    )

    parser.add_argument("--fundus-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--fundus-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", choices=("best", "ema", "auto"), default="best")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))

    args = parser.parse_args()

    case_ids, cohort_metadata = CannulaCohortSampler(args.keypoints, seed=args.cohort_seed).select(
        target_size=args.cohort_size,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(cohort_metadata, indent=2) + "\n")
    print(json.dumps({"cohort": cohort_metadata}, indent=2), flush=True)

    arm_a = _run_arm_a(args, case_ids)
    arm_b = _run_arm_b(args, case_ids)
    comparison = _compare(arm_a, arm_b, case_ids, args.keypoints)
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    print(
        f"[COMPARE] {comparison['paired_case_count']} paired cases -- "
        f"Arm A mean AUC={comparison['mean_auc_arm_a']:.3f} | Arm B mean AUC={comparison['mean_auc_arm_b']:.3f} | "
        f"Arm B wins {comparison['wins_arm_b']}, Arm A wins {comparison['wins_arm_a']}, ties {comparison['ties']}",
        flush=True,
    )
    print(
        f"[ADJUSTED] (Arm B by default, fall back to Arm A when Arm B's tip prediction fails) mean AUC="
        f"{comparison['mean_auc_adjusted']:.3f} | vs. Arm A alone: wins {comparison['wins_adjusted_vs_arm_a']}, "
        f"loses {comparison['loses_adjusted_vs_arm_a']} | fell back to Arm A on "
        f"{comparison['fallback_to_arm_a_count']}/{comparison['paired_case_count']} cases "
        f"({comparison['fallback_to_arm_a_rate']:.1%})",
        flush=True,
    )


if __name__ == "__main__":
    main()
