"""Run registration recipes and record raw results without analysis."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from time import perf_counter
import json
import os
import platform
import subprocess

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.mask_registration import MaskRegistrationPipeline

from .models import BenchmarkCase
from .recorder import JsonlBenchmarkRecorder, json_safe


class RecipeBenchmarkRunner:
    def __init__(
        self,
        recipes: Mapping[str, MaskRegistrationPipeline],
        *,
        evaluator: FidoHomographyEvaluator,
        recorder: JsonlBenchmarkRecorder,
        progress_interval: int = 50,
        run_metadata: dict | None = None,
    ) -> None:
        if progress_interval < 0:
            raise ValueError("progress_interval must be non-negative")
        self.recipes = dict(recipes)
        self.evaluator = evaluator
        self.recorder = recorder
        self.progress_interval = int(progress_interval)
        self.run_metadata = dict(run_metadata or {})

    def run(self, cases: Iterable[BenchmarkCase]) -> dict:
        cases = tuple(cases)
        run_started = perf_counter()
        wall_started = datetime.now(timezone.utc)
        self._write_manifest({
            "schema_version": 2,
            "status": "running",
            "started_at_utc": wall_started.isoformat(),
        })
        completed = skipped = failures = 0
        case_ids = {case.case_id for case in cases}
        for recipe_name, pipeline in self.recipes.items():
            recipe_completed, below_20, auc_sum, recipe_runtime_ms = (
                self._existing_recipe_stats(recipe_name, case_ids)
            )
            next_progress = (
                ((recipe_completed // self.progress_interval) + 1) * self.progress_interval
                if self.progress_interval else None
            )
            print(
                f"[RECIPE START] {recipe_name} | {len(cases)} cases | "
                f"already complete: {recipe_completed}",
                flush=True,
            )
            for case in cases:
                if self.recorder.has(case.case_id, recipe_name):
                    skipped += 1
                    continue
                case_started = perf_counter()
                _reset_peak_gpu_memory()
                result = pipeline.register(case.pair)
                evaluation = self.evaluator.evaluate(
                    result.homography,
                    reference_homography=case.reference_homography,
                    reference_points=case.reference_points,
                    source_points=case.source_points,
                )
                initial_evaluation = None
                if result.initial is not None:
                    initial_evaluation = self.evaluator.evaluate(
                        result.initial.homography,
                        reference_homography=case.reference_homography,
                        reference_points=case.reference_points,
                        source_points=case.source_points,
                    )
                case_runtime_ms = (perf_counter() - case_started) * 1000
                if not result.success:
                    failures += 1
                if evaluation.mean_corner_error_px <= 20:
                    below_20 += 1
                auc_sum += evaluation.fido_auc
                recipe_runtime_ms += case_runtime_ms
                self.recorder.write({
                    "schema_version": 2,
                    "case_id": case.case_id,
                    "recipe": recipe_name,
                    "success": result.success,
                    "method": result.method,
                    "runtime_ms": result.runtime_ms,
                    "case_wall_runtime_ms": case_runtime_ms,
                    "peak_gpu_memory_bytes": _peak_gpu_memory(),
                    "final_homography": result.homography,
                    "initial_homography": (
                        None if result.initial is None else result.initial.homography
                    ),
                    "reference_homography": case.reference_homography,
                    "reference_points": case.reference_points,
                    "source_points": case.source_points,
                    "pipeline_diagnostics": result.diagnostics,
                    "correspondence_diagnostics": (
                        None if result.correspondences is None else result.correspondences.diagnostics
                    ),
                    "filtered_correspondence_count": (
                        None if result.filtered_correspondences is None
                        else len(result.filtered_correspondences.confidence)
                    ),
                    "initial_diagnostics": (
                        None if result.initial is None
                        else compact_diagnostics(result.initial.diagnostics)
                    ),
                    "candidates": [compact_candidate(candidate) for candidate in result.candidates],
                    "initial_evaluation": initial_evaluation,
                    "final_evaluation": evaluation,
                    "mask_metadata": result.processed_pair.metadata,
                })
                completed += 1
                recipe_completed += 1
                if next_progress is not None and recipe_completed >= next_progress:
                    self._print_progress(
                        recipe_name, recipe_completed, len(cases), below_20,
                        auc_sum, recipe_runtime_ms,
                    )
                    next_progress += self.progress_interval
            self._print_progress(
                recipe_name, recipe_completed, len(cases), below_20,
                auc_sum, recipe_runtime_ms, final=True,
            )
        summary = {
            "schema_version": 2,
            "status": "complete",
            "started_at_utc": wall_started.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_wall_runtime_ms": (perf_counter() - run_started) * 1000,
            "completed_case_recipes": completed,
            "skipped_case_recipes": skipped,
            "failed_case_recipes": failures,
        }
        recorded = self._recorded_timing()
        summary.update(recorded)
        self._write_manifest(summary)
        return summary

    @staticmethod
    def _print_progress(
        recipe, completed, total, below_20, auc_sum, runtime_ms, *, final=False
    ) -> None:
        if not completed:
            print(f"[RECIPE FINAL] {recipe} | no cases evaluated", flush=True)
            return
        success_rate = 100.0 * below_20 / completed
        mean_auc = auc_sum / completed
        prefix = "RECIPE FINAL" if final else "PROGRESS"
        print(
            f"[{prefix}] {recipe} | {completed}/{total} cases | "
            f"≤20 px: {below_20}/{completed} ({success_rate:.1f}%) | "
            f"mean AUC: {mean_auc:.4f} | case time: {runtime_ms / 1000:.1f}s | "
            f"mean: {runtime_ms / completed / 1000:.2f}s/case",
            flush=True,
        )

    def _existing_recipe_stats(self, recipe: str, case_ids: set[str]):
        completed = below_20 = 0
        auc_sum = runtime_ms = 0.0
        if not self.recorder.path.exists():
            return completed, below_20, auc_sum, runtime_ms
        with self.recorder.path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("recipe") != recipe or record.get("case_id") not in case_ids:
                    continue
                evaluation = record.get("final_evaluation") or {}
                error = float(evaluation.get("mean_corner_error_px", float("inf")))
                completed += 1
                below_20 += int(error <= 20)
                auc_sum += float(evaluation.get("fido_auc", 0.0))
                runtime_ms += float(record.get("case_wall_runtime_ms", 0.0))
        return completed, below_20, auc_sum, runtime_ms

    def _recorded_timing(self) -> dict:
        """Include prior records when this invocation resumed an interrupted run."""
        count = 0
        total = 0.0
        with self.recorder.path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                count += 1
                total += float(record.get("case_wall_runtime_ms", 0.0))
        return {
            "recorded_case_recipes": count,
            "recorded_case_wall_runtime_ms": total,
        }

    def _write_manifest(self, summary: dict) -> None:
        output = self.recorder.output_directory
        manifest = {
            **summary,
            "recipes": {
                name: getattr(pipeline, "benchmark_specification", {"name": name})
                for name, pipeline in self.recipes.items()
            },
            "environment": environment_metadata(),
            "benchmark_selection": self.run_metadata,
        }
        (output / "run.json").write_text(
            json.dumps(json_safe(manifest), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def environment_metadata() -> dict:
    """Capture enough execution context to interpret remote timings."""
    metadata = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pid": os.getpid(),
        "git_commit": None,
        "torch": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_names": [],
    }
    try:
        metadata["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch
        metadata.update({
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        })
    except ImportError:
        pass
    return metadata


def _reset_peak_gpu_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _peak_gpu_memory() -> int | None:
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except ImportError:
        pass
    return None


def compact_diagnostics(diagnostics: dict) -> dict:
    """Remove dense iteration/inlier arrays while preserving scalar evidence."""
    excluded = {"loss_history", "inlier_mask"}
    return {
        key: json_safe(value)
        for key, value in diagnostics.items()
        if key not in excluded
    }


def compact_candidate(candidate) -> dict:
    return {
        "method": candidate.method,
        "success": candidate.success,
        "runtime_ms": candidate.runtime_ms,
        "homography": json_safe(candidate.homography),
        "diagnostics": compact_diagnostics(candidate.diagnostics),
    }
