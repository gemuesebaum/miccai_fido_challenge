#!/usr/bin/env python3
"""Full-population benchmark of the PCA-boundary cannula pipeline
(``fido_pipeline.keypoint_registration.pca_boundary``, promoted from
notebook 44) -- segmentation-only registration, no tip-detection model at
all, evaluated against the current keypoint-ray standard's own reference
numbers on every cannula-only case across every scenario that has one
(``cannula_only_case_ids`` -- empirically Scenario_02/05/08/10, ~470+
cases), not just a 50-case sample.

One case, one config: unlike the sweep scripts, there is nothing to search
here -- ``pca_boundary.build_pipeline()`` is fixed (see its own
docstring), so this just runs it once over the full population and reports
mean/median AUC, corner-error buckets (<10px / 10-20px / >20px, matching
every other benchmark in this project), and a per-scenario breakdown.

Usage:
    python scripts/benchmark_cannula_pca_boundary.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/cannula_pca_boundary_benchmark/<run_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.benchmarking.cannula_cohort import cannula_only_case_ids
from fido_pipeline.data.fido_dataset import FidoDataset
from fido_pipeline.keypoint_registration import pca_boundary

FAILURE_BUCKET_THRESHOLDS_PX = (10.0, 20.0)  # <10px / 10-20px / >20px(=failure), matching prior full-population benchmarks


def _use_precomputed_oct_projections(pipeline: pca_boundary.PCABoundaryCannulaPipeline) -> None:
    """Same swap every other full-population script in this project uses:
    read OCT input from a precomputed projection cache instead of the raw
    volume (pruned on remote to save space)."""
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _error_bucket(error_px: float | None) -> str:
    if error_px is None:
        return "failure"
    low, high = FAILURE_BUCKET_THRESHOLDS_PX
    if error_px < low:
        return "below_10px"
    if error_px < high:
        return "10_to_20px"
    return "above_20px"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Cap the number of cases (debugging only) -- default runs the FULL cannula-only population.",
    )
    args = parser.parse_args()

    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    by_scenario = cannula_only_case_ids(args.keypoints)
    case_ids = sorted(case_id for ids in by_scenario.values() for case_id in ids)
    if args.limit is not None:
        case_ids = case_ids[: args.limit]
    population_counts = {scenario: len(ids) for scenario, ids in by_scenario.items()}
    print(
        f"{len(case_ids)} cannula-only cases across {len(by_scenario)} scenarios: {population_counts}",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    pipeline = pca_boundary.build_pipeline(
        train_root=args.train_root, roma_repository=args.roma_repository, provider_device=args.device,
        evaluate_against_ground_truth=True,
    )
    _use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    reference_by_id = {reference.case_id: reference for reference in dataset.references}

    scenario_by_case = {case_id: scenario for scenario, ids in by_scenario.items() for case_id in ids}

    records = []
    started_all = perf_counter()
    for index, case_id in enumerate(case_ids):
        reference = reference_by_id.get(case_id)
        if reference is None:
            records.append({
                "case_id": case_id, "scenario": scenario_by_case[case_id], "success": False,
                "auc": 0.0, "error_px": None, "error_bucket": "failure", "failure_reason": "case not found in dataset",
            })
            continue

        case = dataset.load(reference)
        started = perf_counter()
        result = pipeline.run(case)
        runtime_ms = (perf_counter() - started) * 1000

        record = {
            "case_id": case_id, "scenario": scenario_by_case[case_id], "success": result.success,
            "runtime_ms": runtime_ms,
        }
        if not result.success or result.ground_truth_evaluation is None:
            record.update(auc=0.0, error_px=None, error_bucket="failure", failure_reason=result.failure_reason)
        else:
            evaluation = result.ground_truth_evaluation
            error_px = float(evaluation.mean_corner_error_px)
            record.update(
                auc=float(evaluation.fido_auc), error_px=error_px, error_bucket=_error_bucket(error_px),
                pass_at_10=bool(evaluation.pass_thresholds[10]), pass_at_20=bool(evaluation.pass_thresholds[20]),
                failure_reason=None,
            )
        records.append(record)

        if (index + 1) % 25 == 0 or (index + 1) == len(case_ids):
            elapsed = perf_counter() - started_all
            mean_auc_so_far = float(np.mean([r["auc"] for r in records]))
            print(
                f"[{index + 1}/{len(case_ids)}] elapsed={elapsed:.0f}s mean_auc_so_far={mean_auc_so_far:.3f}",
                flush=True,
            )

    (args.output / "cases.jsonl").write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n"
    )

    aucs = [r["auc"] for r in records]
    errors = [r["error_px"] for r in records if r["error_px"] is not None]
    bucket_counts = {
        bucket: sum(1 for r in records if r["error_bucket"] == bucket)
        for bucket in ("below_10px", "10_to_20px", "above_20px", "failure")
    }

    per_scenario = {}
    for scenario in sorted(by_scenario):
        scenario_records = [r for r in records if r["scenario"] == scenario]
        scenario_aucs = [r["auc"] for r in scenario_records]
        per_scenario[scenario] = {
            "case_count": len(scenario_records),
            "mean_auc": float(np.mean(scenario_aucs)) if scenario_aucs else 0.0,
            "success_rate": float(np.mean([r["success"] for r in scenario_records])) if scenario_records else 0.0,
            "error_bucket_counts": {
                bucket: sum(1 for r in scenario_records if r["error_bucket"] == bucket)
                for bucket in ("below_10px", "10_to_20px", "above_20px", "failure")
            },
        }

    summary = {
        "pipeline": "pca_boundary (notebook 44, no tip-detection model)",
        "population_counts": population_counts,
        "case_count": len(records),
        "mean_auc": float(np.mean(aucs)) if aucs else 0.0,
        "median_auc": float(np.median(aucs)) if aucs else 0.0,
        "success_rate": float(np.mean([r["success"] for r in records])) if records else 0.0,
        "median_error_px": float(np.median(errors)) if errors else None,
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "max_error_px": float(np.max(errors)) if errors else None,
        "error_bucket_counts": bucket_counts,
        "error_bucket_percent": {
            bucket: 100.0 * count / len(records) for bucket, count in bucket_counts.items()
        } if records else {},
        "per_scenario": per_scenario,
        "configuration": {
            "rotation_range_deg": pca_boundary.ROTATION_RANGE_DEG,
            "precision_recall_beta": pca_boundary.PRECISION_RECALL_BETA,
            "scale_search_bounds": list(pca_boundary.SCALE_SEARCH_BOUNDS),
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n[SUMMARY]")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
