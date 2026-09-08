#!/usr/bin/env python3
"""Tversky alpha/beta (precision/recall) weight sweep for the cannula
keypoint-ray pipeline's ``TipAxisTverskyRegistrar``, holding everything else
at "current setup" (``tip_correction_radius_px=2.0``,
``registration_freedom='rotation'``, ``rotation_range_deg=5.0`` -- see
``cannula_keypoint_configuration_sweep.py``'s own ``REFERENCE``, which
already showed rotation freedom -- not tip correction -- is the real driver
of the win over Arm A/tool_only).

Motivation: at ``beta=0`` (current setup's own value), ``TipAxisTverskyRegistrar``'s
own docstring notes scale refinement can degenerate into shrinking the OCT
mask toward nothing, since missed coverage (FN) isn't penalized at all --
raising beta taxes that. Since the configuration sweep already showed mean
AUC is fairly flat across reasonable settings, the interesting question here
isn't "does mean AUC move" but "does a nonzero beta shrink the WORST-case
tail" -- this script reports max/p95 corner error and a count of
"catastrophic" (>``CATASTROPHIC_ERROR_PX``) cases per beta value, not just
the mean.

Segmentation + keypoint extraction is precomputed ONCE, shared across every
beta value (same mechanism as ``cannula_keypoint_configuration_sweep.py``).
Uses the SAME cohort (``--cohort-seed``/``--cohort-size``, default 17/50) as
the existing benchmarks, so ``beta=0.0`` here should reproduce "current
setup"'s mean_auc=0.446 as a sanity check.

Usage:
    python scripts/cannula_keypoint_tversky_weight_sweep.py \\
        --raw data/raw --train-root outputs/training \\
        --precompute-cache-dir /local/nvme/$USER/cannula_precompute_cache \\
        --output outputs/cannula_keypoint_tversky_weight_sweep/<run_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.benchmarking import CannulaCohortSampler
from fido_pipeline.keypoint_registration import (
    CorrectedTipDefiner, PrecomputedCaseCache, TipAxisTverskyRegistrar,
)

# alpha = 1 - beta throughout (the "single knob" convention used everywhere
# else in this codebase, see build_pipeline's own docstring) -- 0.5 is added
# explicitly since a plain 0.2 step from 0.0 skips over it, and it's the
# standard balanced-Dice point (alpha=beta=0.5).
BETA_VALUES = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
CATASTROPHIC_ERROR_PX = 50.0

TIP_CORRECTION_RADIUS_PX = 2.0  # "current setup" value -- fixed, not swept here
ROTATION_RANGE_DEG = 5.0        # "current setup" value -- fixed, not swept here
# TipAxisTverskyRegistrar always scores precision/recall now (the plain-
# Tversky formula was removed -- see that class's own docstring). Its class
# default scale_search_bounds=(0.1, 30.0) is wide enough that, once beta>0
# starts rewarding recall/coverage, the search can find a degenerate
# "cheat": blow the OCT mask up until it coincidentally covers enough of
# the CF mask to score well at physically nonsensical, catastrophically
# wrong corner error -- narrowed to the validated standard bound instead.
SCALE_SEARCH_BOUNDS = (0.1, 3.0)


def _use_precomputed_oct_projections_for_cannula(pipeline) -> None:
    """Same swap as ``cannula_registration_hpo.py``'s own private helper --
    duplicated (not imported) since that module keeps it private and this
    script is meant to run standalone."""
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _run_beta(pipeline, precomputed_cases, beta: float) -> dict:
    alpha = 1.0 - beta
    tip_definer = CorrectedTipDefiner(smoothing_radius_px=TIP_CORRECTION_RADIUS_PX)
    registrar = TipAxisTverskyRegistrar(
        tversky_alpha=alpha, tversky_beta=beta,
        anchor_slide_bound_px=0.0, rotation_range_deg=ROTATION_RANGE_DEG,
        scale_search_bounds=SCALE_SEARCH_BOUNDS,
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

    errors = [r["error_px"] for r in records if r.get("error_px") is not None]
    summary = {
        "tversky_alpha": alpha, "tversky_beta": beta,
        "mean_auc": float(np.mean([r["auc"] for r in records])) if records else 0.0,
        "success_rate": float(np.mean([r["success"] for r in records])) if records else 0.0,
        "median_error_px": float(np.median(errors)) if errors else None,
        "max_error_px": float(np.max(errors)) if errors else None,
        "p95_error_px": float(np.percentile(errors, 95)) if errors else None,
        "catastrophic_count": sum(1 for e in errors if e > CATASTROPHIC_ERROR_PX),
        "case_count": len(records), "cases": records,
    }
    print(
        f"[beta={beta:.2f}] mean AUC={summary['mean_auc']:.3f} | median_err={summary['median_error_px']:.1f}px "
        f"max_err={summary['max_error_px']:.1f}px p95_err={summary['p95_error_px']:.1f}px | "
        f"catastrophic(>{CATASTROPHIC_ERROR_PX:.0f}px)={summary['catastrophic_count']}/{summary['case_count']}",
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
        help="Must match the existing benchmarks' --cohort-size for beta=0.0 here to reproduce mean_auc=0.446.",
    )
    parser.add_argument(
        "--cohort-seed", type=int, default=17,
        help="Must match the existing benchmarks' --cohort-seed for beta=0.0 here to reproduce mean_auc=0.446.",
    )
    parser.add_argument("--precompute-cache-dir", type=Path, required=True, help="Point at local SSD.")
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--beta-values", type=float, nargs="+", default=None,
        help=f"Override BETA_VALUES (default: {BETA_VALUES}).",
    )
    args = parser.parse_args()
    beta_values = tuple(args.beta_values) if args.beta_values else BETA_VALUES

    from benchmark_final_pipeline import ProjectionCacheFidoDataset
    from fido_pipeline.keypoint_registration import cannula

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
    for beta in beta_values:
        results[f"beta_{beta:.2f}"] = _run_beta(pipeline, precomputed_cases, beta)

    ranked_by_auc = sorted(results.values(), key=lambda r: r["mean_auc"], reverse=True)
    ranked_by_max_error = sorted(
        results.values(), key=lambda r: r["max_error_px"] if r["max_error_px"] is not None else float("inf"),
    )
    summary = {
        "cohort": cohort_metadata, "case_count": len(case_ids),
        "fixed_configuration": {
            "tip_correction_radius_px": TIP_CORRECTION_RADIUS_PX, "rotation_range_deg": ROTATION_RANGE_DEG,
            "scale_search_bounds": list(SCALE_SEARCH_BOUNDS),
            "catastrophic_error_threshold_px": CATASTROPHIC_ERROR_PX,
        },
        "ranked_by_mean_auc": [
            {"tversky_beta": r["tversky_beta"], "mean_auc": r["mean_auc"]} for r in ranked_by_auc
        ],
        "ranked_by_max_error": [
            {"tversky_beta": r["tversky_beta"], "max_error_px": r["max_error_px"],
             "catastrophic_count": r["catastrophic_count"]}
            for r in ranked_by_max_error
        ],
        "betas": results,
    }
    (args.output / "sweep_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n[RANKED BY MEAN AUC]")
    for row in ranked_by_auc:
        print(f"  beta={row['tversky_beta']:.2f} mean AUC={row['mean_auc']:.3f}")
    print("\n[RANKED BY MAX ERROR -- lower is better, tail-risk view]")
    for row in ranked_by_max_error:
        print(
            f"  beta={row['tversky_beta']:.2f} max_err={row['max_error_px']:.1f}px "
            f"catastrophic={row['catastrophic_count']}"
        )


if __name__ == "__main__":
    main()
