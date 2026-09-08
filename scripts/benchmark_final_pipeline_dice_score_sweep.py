#!/usr/bin/env python3
"""Dice vs. precision/recall-weighted refinement-loss sweep on the current
production ensemble pipeline's "major route" branch -- tip-cropped CF mask
-> RoMa v2 correspondences -> MAGSAC homography fit ->
``ClassAwareDiceRefiner`` (``tool_guided_vessel``, 1064/1214 = 87.6% of
cases in the recorded ``production_ensemble_01__full_pipeline_ensemble_t05_cache``
benchmark run go through exactly this route -- everything else is
`tool_only`/`generic_tool_fallback`/rare multi-tool branches).

Builds the recipe via ``deployment.production_pipeline_recipe`` (the single
source of truth for "the 30 pipeline" -- see that module's own docstring)
ONCE, then mutates the ONE `ClassAwareDiceRefiner` instance shared by every
dice-refined branch
(``branch.pipeline.recipe.refiner`` -- the documented way to inspect/replace
a branch's own objects, see ``RegistrationBranch``'s docstring) in place
between configurations, rather than reloading all 12 segmenter checkpoints
per configuration.

Two axes:
- **loss**: `'dice'` (current production loss, no beta) vs.
  `'precision_recall'` swept over `BETA_VALUES` (beta weights recall,
  `1 - beta` weights precision -- same single-knob convention as the cannula
  keypoint-ray registrar's `TipAxisTverskyRegistrar`, deliberately NOT
  called "tversky" anywhere in this script or its output).
- **class_weights**: `'current'` (production: `{"vessels": 7.32038031528287,
  "forceps": 1.0, "endoilluminator": 0.5, "cannula": 0.5}`, see
  `deployment/pipeline_recipe.py`) vs. `'equal'` (every active class
  weighted 1.0).

The cohort is filtered from an existing recorded benchmark run's
`adaptive_branch` column (no re-derivation here) so every sampled case is
guaranteed to actually exercise the refiner, and deliberately kept small
(50-100 cases, NOT the full ~1064-case `tool_guided_vessel` population) --
just enough to see whether either axis changes anything at all.

Usage:
    python scripts/benchmark_final_pipeline_dice_score_sweep.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/benchmark_final_pipeline_dice_score_sweep/<run_id>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner, select_case_ids
from fido_pipeline.deployment import production_pipeline_recipe

# Current production weights (deployment/pipeline_recipe.py's default_fido_pipeline_recipe
# -- full-precision floats, an HPO-searched point, not a hand pick).
CURRENT_CLASS_WEIGHTS = {"vessels": 7.32038031528287, "forceps": 1.0, "endoilluminator": 0.5, "cannula": 0.5}
EQUAL_CLASS_WEIGHTS = {name: 1.0 for name in CURRENT_CLASS_WEIGHTS}
WEIGHTING_SCHEMES = {"current": CURRENT_CLASS_WEIGHTS, "equal": EQUAL_CLASS_WEIGHTS}
BETA_VALUES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _load_reference_branch_case_ids(reference_benchmark: Path, branch: str) -> tuple[str, ...]:
    with reference_benchmark.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matches = tuple(row["case_id"] for row in rows if row.get("adaptive_branch") == branch)
    if not matches:
        raise ValueError(f"no cases with adaptive_branch={branch!r} found in {reference_benchmark}")
    return matches


def _run_configuration(
    *, name: str, pipeline, dice_refiner, args, case_ids, dataset,
    dice_class_weights: dict, dice_score_mode: str, dice_precision_recall_beta: float,
) -> dict:
    # Mutate the ONE shared refiner in place -- refine() reads
    # self.class_weights/self.settings fresh on every call, so this takes
    # effect on the very next case without rebuilding the pipeline.
    dice_refiner.class_weights = dict(dice_class_weights)
    dice_refiner.settings["score_mode"] = dice_score_mode
    dice_refiner.settings["precision_recall_beta"] = dice_precision_recall_beta

    runner = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output / name, name=name,
        resume=True, progress_interval=args.progress_interval,
        metadata={
            "dice_class_weights": dice_class_weights, "dice_score_mode": dice_score_mode,
            "dice_precision_recall_beta": dice_precision_recall_beta,
        },
        dataset=dataset,
    )
    summary = runner.run(case_ids=case_ids)
    print(
        f"[{name}] mean AUC={summary['mean_auc']:.3f} mean_err={summary['mean_corner_error_px']:.1f}px "
        f"<=20px={summary['within_20_px_percent']:.1f}%",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument(
        "--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"),
    )
    parser.add_argument(
        "--reference-benchmark", type=Path,
        default=Path(
            "outputs/pipeline_benchmarks/production_ensemble_01__full_pipeline_ensemble_t05_cache/cases.csv"
        ),
        help="Existing recorded benchmark CSV to filter the cohort by adaptive_branch (no re-derivation).",
    )
    parser.add_argument("--reference-branch", default="tool_guided_vessel")
    parser.add_argument(
        "--cohort-size", type=int, default=60,
        help="Small (50-100), NOT the full reference-branch population -- kept cheap since this is a "
        "first look at whether either axis changes anything at all, not a final verdict.",
    )
    parser.add_argument("--cohort-seed", type=int, default=17)
    args = parser.parse_args()

    branch_case_ids = _load_reference_branch_case_ids(args.reference_benchmark, args.reference_branch)
    subset = select_case_ids(branch_case_ids, size=args.cohort_size, seed=args.cohort_seed)
    case_ids = subset.case_ids
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(subset.metadata, indent=2) + "\n")
    print(
        f"{len(case_ids)}/{len(branch_case_ids)} '{args.reference_branch}'-branch cases sampled "
        f"(seed={args.cohort_seed})",
        flush=True,
    )

    recipe = production_pipeline_recipe(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
        name="benchmark_final_pipeline_dice_score_sweep",
    )
    # branch.pipeline.recipe.<field> is the documented way to inspect/replace
    # a branch's own objects (RegistrationBranch's own docstring) --
    # tool_guided_vessel/multi_tool_paired_vessel/multi_tool_ambiguous_vessel/
    # vessel_primary/tool_ilm_guided all share this ONE ClassAwareDiceRefiner
    # instance (production_pipeline_recipe's own construction), so grabbing
    # it via any one of them patches every branch at once.
    dice_refiner = recipe.tool_guided_vessel.pipeline.recipe.refiner
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)

    results = {}
    for weighting_name, weights in WEIGHTING_SCHEMES.items():
        dice_name = f"dice_{weighting_name}_weights"
        results[dice_name] = _run_configuration(
            name=dice_name, pipeline=pipeline, dice_refiner=dice_refiner, args=args, case_ids=case_ids,
            dataset=dataset, dice_class_weights=weights, dice_score_mode="dice", dice_precision_recall_beta=0.5,
        )
        for beta in BETA_VALUES:
            pr_name = f"precision_recall_beta_{beta:.2f}_{weighting_name}_weights"
            results[pr_name] = _run_configuration(
                name=pr_name, pipeline=pipeline, dice_refiner=dice_refiner, args=args, case_ids=case_ids,
                dataset=dataset, dice_class_weights=weights, dice_score_mode="precision_recall",
                dice_precision_recall_beta=beta,
            )

    ranked = sorted(results.items(), key=lambda item: item[1]["mean_auc"], reverse=True)
    summary = {
        "cohort": subset.metadata, "case_count": len(case_ids),
        "reference_benchmark": str(args.reference_benchmark), "reference_branch": args.reference_branch,
        "ranked_by_mean_auc": [
            {"name": name, "mean_auc": result["mean_auc"], "mean_corner_error_px": result["mean_corner_error_px"]}
            for name, result in ranked
        ],
        "configurations": {
            name: {key: value for key, value in result.items() if key != "environment"}
            for name, result in results.items()
        },
    }
    (args.output / "sweep_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")

    print("\n[RANKED BY MEAN AUC]")
    for name, result in ranked:
        print(f"  {name:<40} mean AUC={result['mean_auc']:.3f} mean_err={result['mean_corner_error_px']:.1f}px")


if __name__ == "__main__":
    main()
