"""Reusable end-to-end challenge benchmark for arbitrary homography pipelines."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from fido_pipeline.data import FidoDataset
from fido_pipeline.evaluation import FidoHomographyEvaluator

from .recorder import JsonlBenchmarkRecorder, json_safe
from .runner import compact_diagnostics, environment_metadata


class ChallengePipelineBenchmarkRunner:
    """Evaluate any raw-input pipeline using the official FIDO AUC definition.

    The only required pipeline contract is ``predict(oct_volume, fundus_image)``
    returning either a result with ``homography`` or a 3x3 homography directly.
    One JSONL record is flushed after every case, making long remote runs safely
    resumable and keeping evaluation independent of model architecture.
    """

    def __init__(
        self, pipeline, *, raw_root: str | Path, output_directory: str | Path,
        name: str = "pipeline", resume: bool = True, progress_interval: int = 10,
        metadata: dict | None = None, dataset=None,
    ) -> None:
        self.pipeline = pipeline
        # dataset overrides the default FidoDataset(raw_root) -- must expose
        # ``.references`` and ``.load(reference) -> FidoCase``. Used e.g. when
        # raw OCT volumes are unavailable and a precomputed projection cache
        # must be substituted (see scripts/benchmark_final_pipeline.py).
        self.dataset = FidoDataset(raw_root) if dataset is None else dataset
        self.output = Path(output_directory)
        self.name = str(name)
        self.resume = bool(resume)
        self.progress_interval = int(progress_interval)
        self.metadata = dict(metadata or {})
        self.evaluator = FidoHomographyEvaluator(maximum_auc_threshold_px=20)

    def run(self, *, case_ids=None) -> dict:
        references = tuple(self.dataset.references)
        if case_ids is not None:
            requested = tuple(dict.fromkeys(map(str, case_ids)))
            by_id = {reference.case_id: reference for reference in references}
            missing = tuple(case_id for case_id in requested if case_id not in by_id)
            if missing:
                raise ValueError(f"unknown case IDs: {missing}")
            references = tuple(by_id[case_id] for case_id in requested)
        started = perf_counter()
        self.output.mkdir(parents=True, exist_ok=True)
        recorder = JsonlBenchmarkRecorder(self.output, resume=self.resume)
        try:
            completed = sum(recorder.has(ref.case_id, self.name) for ref in references)
            print(
                f"[PIPELINE BENCHMARK] {self.name} | {len(references)} cases | "
                f"already recorded: {completed}", flush=True,
            )
            for index, reference in enumerate(references, 1):
                if recorder.has(reference.case_id, self.name):
                    continue
                recorder.write(self._evaluate_case(reference, index, len(references)))
                completed += 1
                if self.progress_interval and (
                    completed % self.progress_interval == 0 or completed == len(references)
                ):
                    interim = self._summarize(self._records())
                    print(
                        f"[PROGRESS] {completed}/{len(references)} | "
                        f"AUC {interim['mean_auc']:.4f} | "
                        f"≤20px {interim['within_20_px_percent']:.1f}% | "
                        f"pipeline failures {interim['pipeline_failure_count']}",
                        flush=True,
                    )
        finally:
            recorder.close()
        records = self._records()
        summary = self._summarize(records)
        summary.update({
            "schema_version": 1, "name": self.name, "status": "complete",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_runtime_seconds": perf_counter() - started,
            "requested_cases": len(references),
            "metadata": self.metadata,
            "environment": environment_metadata(),
        })
        self._write_products(records, summary)
        print(
            f"[FINAL] N={summary['case_count']} AUC={summary['mean_auc']:.6f} "
            f"mean={summary['mean_corner_error_px']:.2f}px "
            f"median={summary['median_corner_error_px']:.2f}px "
            f"≤20px={summary['within_20_px_percent']:.1f}%",
            flush=True,
        )
        return summary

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
            evaluation = self.evaluator.evaluate(
                homography, reference_homography=case.ground_truth,
            )
            pipeline_success = bool(getattr(prediction, "success", True))
            registration = getattr(prediction, "registration", None)
            trace = getattr(getattr(self.pipeline, "registration_pipeline", None), "last_trace", None)
            wall_runtime_ms = (perf_counter() - started) * 1000
            correspondence_diagnostics = (
                None if registration is None or registration.correspondences is None
                else compact_diagnostics(registration.correspondences.diagnostics)
            )
            return {
                **base,
                "success": pipeline_success,
                "pipeline_success": pipeline_success,
                "challenge_success_20px": evaluation.mean_corner_error_px <= 20,
                "failure_type": (
                    None if pipeline_success and evaluation.mean_corner_error_px <= 20
                    else "pipeline_failure" if not pipeline_success else "error_above_20px"
                ),
                "runtime_ms": getattr(prediction, "runtime_ms", wall_runtime_ms),
                "case_wall_runtime_ms": wall_runtime_ms,
                "pipeline_runtime_ms": getattr(prediction, "runtime_ms", None),
                "method": None if registration is None else registration.method,
                "homography": homography,
                "final_homography": homography,
                "reference_homography": case.ground_truth,
                "final_evaluation": evaluation,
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
                "initial_evaluation": None,
                "candidates": [],
                "adaptive_trace": None if trace is None else trace.summary(),
                "exception": None,
            }
        except Exception as error:
            return {
                **base, "success": False, "pipeline_success": False,
                "challenge_success_20px": False, "failure_type": "exception",
                "runtime_ms": (perf_counter() - started) * 1000,
                "case_wall_runtime_ms": (perf_counter() - started) * 1000,
                "final_evaluation": {
                    "mean_corner_error_px": float("inf"), "fido_auc": 0.0,
                    "pass_thresholds": {10: False, 20: False},
                },
                "exception": {
                    "type": type(error).__name__, "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            }

    def _records(self):
        rows = []
        path = self.output / "cases.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("recipe") == self.name:
                            rows.append(row)
        return sorted(rows, key=lambda row: row["case_id"])

    @staticmethod
    def _summarize(records):
        errors = np.asarray([
            float(row["final_evaluation"]["mean_corner_error_px"]) for row in records
        ], dtype=float)
        auc = np.asarray([
            float(row["final_evaluation"]["fido_auc"]) for row in records
        ], dtype=float)
        finite = errors[np.isfinite(errors)]
        scenario_rows = defaultdict(list)
        for row in records:
            scenario_rows[row["scenario"]].append(row)
        scenario_summary = {}
        for scenario, rows in sorted(scenario_rows.items()):
            values = np.asarray([float(row["final_evaluation"]["fido_auc"]) for row in rows])
            scenario_errors = np.asarray([
                float(row["final_evaluation"]["mean_corner_error_px"]) for row in rows
            ])
            scenario_summary[scenario] = {
                "case_count": len(rows), "mean_auc": float(values.mean()),
                "within_20_px_percent": float(100 * np.mean(scenario_errors <= 20)),
                "pipeline_failure_count": sum(not row.get("pipeline_success", False) for row in rows),
            }
        failures = [row for row in records if row.get("failure_type")]
        return {
            "case_count": len(records),
            "mean_auc": float(auc.mean()) if len(auc) else 0.0,
            "challenge_auc": float(auc.mean()) if len(auc) else 0.0,
            "auc_sum": float(auc.sum()),
            "mean_corner_error_px": float(finite.mean()) if len(finite) else float("inf"),
            "median_corner_error_px": float(np.median(finite)) if len(finite) else float("inf"),
            "p90_corner_error_px": float(np.percentile(finite, 90)) if len(finite) else float("inf"),
            "within_10_px_count": int(np.sum(errors <= 10)),
            "within_20_px_count": int(np.sum(errors <= 20)),
            "within_10_px_percent": float(100 * np.mean(errors <= 10)) if len(errors) else 0.,
            "within_20_px_percent": float(100 * np.mean(errors <= 20)) if len(errors) else 0.,
            "pipeline_failure_count": sum(not row.get("pipeline_success", False) for row in records),
            "exception_count": sum(row.get("failure_type") == "exception" for row in records),
            "failed_case_count": len(failures),
            "failed_case_ids": [row["case_id"] for row in failures],
            "failure_types": dict(Counter(row["failure_type"] for row in failures)),
            "scenario_summary": scenario_summary,
        }

    def _write_products(self, records, summary):
        (self.output / "summary.json").write_text(
            json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        failures = [row for row in records if row.get("failure_type")]
        (self.output / "failures.json").write_text(
            json.dumps(json_safe(failures), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        fields = (
            "case_id", "scenario", "pipeline_success", "challenge_success_20px",
            "failure_type", "fido_auc", "mean_corner_error_px", "runtime_ms",
            "registration_method", "adaptive_branch", "exception_type",
        )
        with (self.output / "cases.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fields); writer.writeheader()
            for row in records:
                evaluation = row.get("final_evaluation") or {}
                trace = row.get("adaptive_trace") or {}
                exception = row.get("exception") or {}
                writer.writerow({
                    "case_id": row["case_id"], "scenario": row["scenario"],
                    "pipeline_success": row.get("pipeline_success"),
                    "challenge_success_20px": row.get("challenge_success_20px"),
                    "failure_type": row.get("failure_type"),
                    "fido_auc": evaluation.get("fido_auc"),
                    "mean_corner_error_px": evaluation.get("mean_corner_error_px"),
                    "runtime_ms": row.get("runtime_ms"),
                    "registration_method": row.get("registration_method"),
                    "adaptive_branch": trace.get("branch"),
                    "exception_type": exception.get("type"),
                })
