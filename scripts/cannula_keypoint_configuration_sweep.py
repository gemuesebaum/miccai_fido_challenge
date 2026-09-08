#!/usr/bin/env python3
"""Manual configuration sweep for the cannula keypoint-ray pipeline (Arm B)
-- a handful of hand-picked variants instead of an Optuna search, since the
HPO sweep (`cannula_registration_hpo.py`) didn't converge to anything
clearly better than hand-picked defaults. Segmentation + keypoint extraction
(`ToolKeypointRegistrationPipeline.precompute()`) is parameter-independent
and runs exactly ONCE per case, shared across every variant below -- only
the cheap tip-definition -> registration -> evaluation chain
(`finish()`) is re-run per configuration.

Uses the SAME cohort (case_ids) as the already-run 50-case A/B benchmark
(`cannula_tool_only_vs_keypoint_benchmark.py`, `--cohort-seed 17
--cohort-size 50` by default) so every number here is directly comparable to
the existing references WITHOUT rerunning either of them:
  - Arm A (tool_only/RoMa):                           mean AUC = 0.230
  - "current setup" (tip_correction_radius_px=2.0,
    registration_freedom='rotation', rotation_range_deg=5.0): mean AUC = 0.446
Both are recorded verbatim in this script's own output (`reference` key in
`sweep_summary.json`) purely for convenience -- they are NOT recomputed.

Usage:
    python scripts/cannula_keypoint_configuration_sweep.py \\
        --raw data/raw --train-root outputs/training \\
        --precompute-cache-dir /local/nvme/$USER/cannula_precompute_cache \\
        --output outputs/cannula_keypoint_configuration_sweep/<run_id>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.benchmarking import CannulaCohortSampler
from fido_pipeline.keypoint_registration import (
    CorrectedTipDefiner, PrecomputedCaseCache, TipAxisTverskyRegistrar, cannula,
)

REFERENCE = {
    "note": "not rerun here -- already computed on the same cohort_seed/cohort_size",
    "arm_a_tool_only_mean_auc": 0.23047619047619045,
    "current_setup_mean_auc": 0.4457142857142858,
    "current_setup_configuration": {
        "tip_correction_radius_px": 2.0, "registration_freedom": "rotation", "rotation_range_deg": 5.0,
    },
}


@dataclass(frozen=True, slots=True)
class Configuration:
    name: str
    tip_correction_radius_px: float
    registration_freedom: str  # 'none' | 'translation' | 'rotation' -- documentation only, not read by the loop
    translation_range_px: float
    rotation_range_deg: float


# Each variant changes exactly ONE axis away from "current setup"
# (tip_correction_radius_px=2.0, rotation +/-5deg -- see REFERENCE above,
# deliberately excluded from this list since it doesn't need rerunning):
# tip correction on/off, freedom type (none/translation/rotation), and
# range magnitude (narrower/wider) for whichever freedom is active.
CONFIGURATIONS = (
    Configuration("no_tip_correction", 0.0, "rotation", 0.0, 5.0),
    Configuration("translation_instead_of_rotation", 2.0, "translation", 10.0, 0.0),
    Configuration("no_freedom", 2.0, "none", 0.0, 0.0),
    Configuration("rotation_wider", 2.0, "rotation", 0.0, 10.0),
    Configuration("rotation_narrower", 2.0, "rotation", 0.0, 2.0),
    Configuration("translation_wider", 2.0, "translation", 20.0, 0.0),
    Configuration("translation_narrower", 2.0, "translation", 5.0, 0.0),
)


def _use_precomputed_oct_projections_for_cannula(pipeline) -> None:
    """Same swap as ``cannula_registration_hpo.py``'s own private helper --
    duplicated (not imported) since that module keeps it private and this
    script is meant to run standalone. See that module for the full
    rationale (raw OCT volumes pruned on remote after projection caching)."""
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _run_configuration(pipeline, precomputed_cases, configuration: Configuration) -> dict:
    tip_definer = CorrectedTipDefiner(smoothing_radius_px=configuration.tip_correction_radius_px)
    # Same registrar construction as cannula.build_pipeline itself
    # (PRECISION_RECALL_BETA=0.25, every grid-size/downsampling knob left at
    # the class default) -- only anchor_slide_bound_px/rotation_range_deg
    # vary per variant, so the comparison isolates exactly that, nothing else.
    registrar = TipAxisTverskyRegistrar(
        tversky_alpha=1.0 - cannula.PRECISION_RECALL_BETA, tversky_beta=cannula.PRECISION_RECALL_BETA,
        anchor_slide_bound_px=configuration.translation_range_px, rotation_range_deg=configuration.rotation_range_deg,
    )

    records = []
    for precomputed in precomputed_cases:
        started = perf_counter()
        result = pipeline.finish(
            precomputed, cf_tip_definer=tip_definer, oct_tip_definer=tip_definer, registrar=registrar,
        )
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

    summary = {
        "configuration": {
            "name": configuration.name, "tip_correction_radius_px": configuration.tip_correction_radius_px,
            "registration_freedom": configuration.registration_freedom,
            "translation_range_px": configuration.translation_range_px,
            "rotation_range_deg": configuration.rotation_range_deg,
        },
        "mean_auc": float(np.mean([r["auc"] for r in records])) if records else 0.0,
        "success_rate": float(np.mean([r["success"] for r in records])) if records else 0.0,
        "case_count": len(records), "cases": records,
    }
    print(
        f"[{configuration.name}] mean AUC={summary['mean_auc']:.3f} success_rate={summary['success_rate']:.2f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--cohort-size", type=int, default=50,
        help="Must match the already-run A/B benchmark's --cohort-size to reuse its reference numbers.",
    )
    parser.add_argument(
        "--cohort-seed", type=int, default=17,
        help="Must match the already-run A/B benchmark's --cohort-seed to reuse its reference numbers.",
    )
    parser.add_argument("--precompute-cache-dir", type=Path, required=True, help="Point at local SSD.")
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    case_ids, cohort_metadata = CannulaCohortSampler(args.keypoints, seed=args.cohort_seed).select(
        target_size=args.cohort_size,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(cohort_metadata, indent=2) + "\n")
    print(json.dumps({"cohort": cohort_metadata}, indent=2), flush=True)

    pipeline = cannula.build_pipeline(
        train_root=args.train_root, roma_repository=args.roma_repository, provider_device=args.device,
        evaluate_against_ground_truth=True,
    )
    _use_precomputed_oct_projections_for_cannula(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    precomputed_cases = PrecomputedCaseCache(pipeline, dataset, args.precompute_cache_dir).materialize(case_ids)

    results = {}
    for configuration in CONFIGURATIONS:
        results[configuration.name] = _run_configuration(pipeline, precomputed_cases, configuration)

    ranked = sorted(results.values(), key=lambda r: r["mean_auc"], reverse=True)
    summary = {
        "cohort": cohort_metadata, "case_count": len(case_ids), "reference": REFERENCE,
        "ranked_by_mean_auc": [{"name": r["configuration"]["name"], "mean_auc": r["mean_auc"]} for r in ranked],
        "configurations": results,
    }
    (args.output / "sweep_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n[RANKED] (reference: current_setup mean AUC=0.446, not rerun; arm_a_tool_only mean AUC=0.230)")
    for row in ranked:
        print(f"  {row['configuration']['name']:<32} mean AUC={row['mean_auc']:.3f}")


if __name__ == "__main__":
    main()
