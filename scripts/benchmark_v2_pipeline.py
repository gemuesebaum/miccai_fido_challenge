#!/usr/bin/env python3
"""Full-dataset benchmark of the v2 registration pipeline, with the extra
per-case diagnostics needed to find remaining hard cases and measure exactly
what v2 changed, not just the aggregate AUC:

- ``adaptive_branch`` -- which of the 4 v2 branches fired (already tracked
  by ``ChallengePipelineBenchmarkRunner``, just surfaced here alongside
  everything else).
- ``initial_evaluation`` -- GT error/AUC BEFORE Dice refinement, for the two
  branches that actually refine (``tool_guided_vessel``, ``vessel_primary``).
  The base runner records this field but always leaves it ``None`` --
  filled in here by converting ``registration.initial.homography``
  (mask-space) to source-space the same way the final homography is (using
  the same ``fundus_mask.source_to_mask``/``oct_mask.source_to_mask``
  already available on the prediction), then evaluating it against the same
  GT. ``tool_only``/``generic_fallback`` never refine, so this is ``None``
  there by construction, not a gap.
- ``error_bucket`` -- ``<=10px`` / ``10-20px`` / ``>20px (failure)``, the
  three-way split this session's earlier benchmarks also tracked, computed
  explicitly here (not just derivable from the raw error) so it's directly
  groupable in the summary and the CSV.

Uses ``ProjectionCacheFidoDataset`` (precomputed OCT en-face projections),
same as every other full-dataset run this session -- raw OCT volumes are
pruned on remote once cached.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner, json_safe
from fido_pipeline.benchmarking.runner import compact_diagnostics
from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.mask_registration.v2 import PipelineRecipeV2, build_registration_pipeline_v2


def _error_bucket(mean_corner_error_px: float) -> str:
    if not np.isfinite(mean_corner_error_px):
        return ">20px (failure)"
    if mean_corner_error_px <= 10:
        return "<=10px"
    if mean_corner_error_px <= 20:
        return "10-20px"
    return ">20px (failure)"


class V2ChallengePipelineBenchmarkRunner(ChallengePipelineBenchmarkRunner):
    def _evaluate_case(self, reference, index, total):
        started = perf_counter()
        base = {
            "schema_version": 1, "recipe": self.name,
            "case_id": reference.case_id, "scenario": reference.scenario,
            "dataset_index": index - 1, "dataset_total": total,
        }
        try:
            case = self.dataset.load(reference)
            if case.ground_truth is None:
                raise ValueError("ground-truth homography is unavailable")
            prediction = self.pipeline.predict(case.oct_volume, case.microscope_image)
            homography = getattr(prediction, "homography", prediction)
            evaluation = self.evaluator.evaluate(homography, reference_homography=case.ground_truth)
            pipeline_success = bool(getattr(prediction, "success", True))
            registration = getattr(prediction, "registration", None)
            trace = getattr(getattr(self.pipeline, "registration_pipeline", None), "last_trace", None)
            wall_runtime_ms = (perf_counter() - started) * 1000

            initial_evaluation = None
            initial = getattr(registration, "initial", None)
            if (
                initial is not None and getattr(initial, "success", False)
                and getattr(prediction, "fundus_mask", None) is not None
                and getattr(prediction, "oct_mask", None) is not None
            ):
                fixed_source_to_mask = prediction.fundus_mask.source_to_mask
                moving_source_to_mask = prediction.oct_mask.source_to_mask
                initial_source_homography = (
                    np.linalg.inv(fixed_source_to_mask) @ initial.homography @ moving_source_to_mask
                )
                initial_source_homography = initial_source_homography / initial_source_homography[2, 2]
                initial_eval = self.evaluator.evaluate(
                    initial_source_homography, reference_homography=case.ground_truth,
                )
                initial_evaluation = {
                    "fido_auc": float(initial_eval.fido_auc),
                    "mean_corner_error_px": float(initial_eval.mean_corner_error_px),
                    "pass_thresholds": {str(k): v for k, v in initial_eval.pass_thresholds.items()},
                }

            correspondence_diagnostics = (
                None if registration is None or registration.correspondences is None
                else compact_diagnostics(registration.correspondences.diagnostics)
            )
            adaptive_trace = None if trace is None else trace.summary()
            return {
                **base,
                "success": pipeline_success, "pipeline_success": pipeline_success,
                "challenge_success_20px": evaluation.mean_corner_error_px <= 20,
                "failure_type": (
                    None if pipeline_success and evaluation.mean_corner_error_px <= 20
                    else "pipeline_failure" if not pipeline_success else "error_above_20px"
                ),
                "runtime_ms": getattr(prediction, "runtime_ms", wall_runtime_ms),
                "case_wall_runtime_ms": wall_runtime_ms,
                "pipeline_runtime_ms": getattr(prediction, "runtime_ms", None),
                "method": None if registration is None else registration.method,
                "final_evaluation": {
                    "fido_auc": float(evaluation.fido_auc),
                    "mean_corner_error_px": float(evaluation.mean_corner_error_px),
                    "pass_thresholds": {str(k): v for k, v in evaluation.pass_thresholds.items()},
                },
                "initial_evaluation": initial_evaluation,
                "error_bucket": _error_bucket(evaluation.mean_corner_error_px),
                "point_errors_px": evaluation.point_errors,
                "pipeline_diagnostics": getattr(prediction, "diagnostics", {}),
                "registration_method": None if registration is None else registration.method,
                "registration_success": None if registration is None else registration.success,
                "registration_diagnostics": (
                    None if registration is None else compact_diagnostics(registration.diagnostics)
                ),
                "correspondence_diagnostics": correspondence_diagnostics,
                "filtered_correspondence_count": (
                    None if registration is None or registration.filtered_correspondences is None
                    else len(registration.filtered_correspondences.confidence)
                ),
                "adaptive_branch": None if adaptive_trace is None else adaptive_trace.get("branch"),
                "candidates": [],
                "adaptive_trace": adaptive_trace,
                "exception": None,
            }
        except Exception as error:  # noqa: BLE001 -- one bad case must not kill the whole benchmark
            return {
                **base, "success": False, "pipeline_success": False,
                "challenge_success_20px": False, "failure_type": "exception",
                "runtime_ms": (perf_counter() - started) * 1000,
                "case_wall_runtime_ms": (perf_counter() - started) * 1000,
                "final_evaluation": {
                    "mean_corner_error_px": float("inf"), "fido_auc": 0.0,
                    "pass_thresholds": {"10": False, "20": False},
                },
                "initial_evaluation": None, "error_bucket": ">20px (failure)", "adaptive_branch": None,
                "exception": {
                    "type": type(error).__name__, "message": str(error),
                    "traceback": __import__("traceback").format_exc(),
                },
            }

    @staticmethod
    def _summarize(records):
        base_summary = ChallengePipelineBenchmarkRunner._summarize(records)

        errors = np.asarray([float(row["final_evaluation"]["mean_corner_error_px"]) for row in records])
        base_summary["above_20_px_count"] = int(np.sum(~(errors <= 20)))
        base_summary["above_20_px_percent"] = float(100 * np.mean(~(errors <= 20))) if len(errors) else 0.0
        base_summary["error_bucket_counts"] = dict(Counter(row["error_bucket"] for row in records))

        by_branch = defaultdict(list)
        for row in records:
            by_branch[row.get("adaptive_branch") or "unknown"].append(row)
        branch_summary = {}
        for branch, rows in sorted(by_branch.items()):
            branch_errors = np.asarray([float(r["final_evaluation"]["mean_corner_error_px"]) for r in rows])
            branch_auc = np.asarray([float(r["final_evaluation"]["fido_auc"]) for r in rows])
            entry = {
                "case_count": len(rows),
                "mean_auc": float(branch_auc.mean()),
                "mean_corner_error_px": float(branch_errors[np.isfinite(branch_errors)].mean())
                if np.isfinite(branch_errors).any() else float("inf"),
                "error_bucket_counts": dict(Counter(r["error_bucket"] for r in rows)),
            }
            refined = [r for r in rows if r.get("initial_evaluation") is not None]
            if refined:
                before_auc = np.asarray([r["initial_evaluation"]["fido_auc"] for r in refined])
                after_auc = np.asarray([r["final_evaluation"]["fido_auc"] for r in refined])
                before_err = np.asarray([r["initial_evaluation"]["mean_corner_error_px"] for r in refined])
                after_err = np.asarray([r["final_evaluation"]["mean_corner_error_px"] for r in refined])
                entry["dice_refinement"] = {
                    "case_count": len(refined),
                    "mean_auc_before": float(before_auc.mean()), "mean_auc_after": float(after_auc.mean()),
                    "mean_auc_delta": float((after_auc - before_auc).mean()),
                    "mean_error_before_px": float(before_err.mean()), "mean_error_after_px": float(after_err.mean()),
                    "improved_count": int(np.sum(after_auc > before_auc)),
                    "worsened_count": int(np.sum(after_auc < before_auc)),
                    "unchanged_count": int(np.sum(after_auc == before_auc)),
                }
            branch_summary[branch] = entry
        base_summary["branch_summary"] = branch_summary
        return base_summary

    def _write_products(self, records, summary):
        import csv
        import json

        (self.output / "summary.json").write_text(
            json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        failures = [row for row in records if row.get("failure_type")]
        (self.output / "failures.json").write_text(
            json.dumps(json_safe(failures), indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        fields = (
            "case_id", "scenario", "pipeline_success", "challenge_success_20px",
            "failure_type", "fido_auc", "mean_corner_error_px", "error_bucket",
            "initial_fido_auc", "initial_mean_corner_error_px",
            "runtime_ms", "registration_method", "adaptive_branch", "exception_type",
        )
        with (self.output / "cases.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            for row in records:
                evaluation = row.get("final_evaluation") or {}
                initial_evaluation = row.get("initial_evaluation") or {}
                exception = row.get("exception") or {}
                writer.writerow({
                    "case_id": row["case_id"], "scenario": row["scenario"],
                    "pipeline_success": row.get("pipeline_success"),
                    "challenge_success_20px": row.get("challenge_success_20px"),
                    "failure_type": row.get("failure_type"),
                    "fido_auc": evaluation.get("fido_auc"),
                    "mean_corner_error_px": evaluation.get("mean_corner_error_px"),
                    "error_bucket": row.get("error_bucket"),
                    "initial_fido_auc": initial_evaluation.get("fido_auc"),
                    "initial_mean_corner_error_px": initial_evaluation.get("mean_corner_error_px"),
                    "runtime_ms": row.get("runtime_ms"),
                    "registration_method": row.get("registration_method"),
                    "adaptive_branch": row.get("adaptive_branch"),
                    "exception_type": exception.get("type"),
                })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_full")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument(
        "--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"),
    )
    parser.add_argument("--enable-cannula-keypoint-ray", type=int, default=1)
    parser.add_argument("--presence-relative-fraction", type=float, default=0.05)
    parser.add_argument("--cannula-precision-recall-beta", type=float, default=0.25)
    args = parser.parse_args()

    recipe = PipelineRecipeV2(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
        enable_cannula_keypoint_ray=bool(args.enable_cannula_keypoint_ray),
        presence_relative_fraction=args.presence_relative_fraction,
        cannula_precision_recall_beta=args.cannula_precision_recall_beta,
    )
    pipeline = build_registration_pipeline_v2(recipe)
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={"recipe": "v2_pipeline", "device": args.device, "recipe_fields": {
            "presence_relative_fraction": recipe.presence_relative_fraction,
            "keep_largest_component": recipe.keep_largest_component,
            "remove_endoilluminator": recipe.remove_endoilluminator,
            "enable_cannula_keypoint_ray": recipe.enable_cannula_keypoint_ray,
            "cannula_precision_recall_beta": recipe.cannula_precision_recall_beta,
        }},
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(json_safe({k: v for k, v in summary.items() if k not in ("scenario_summary", "branch_summary")}))
    print("branch_summary:", json_safe(summary.get("branch_summary", {})))


if __name__ == "__main__":
    main()
