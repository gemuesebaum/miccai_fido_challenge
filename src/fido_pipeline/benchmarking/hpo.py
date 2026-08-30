"""Resumable, three-seed Optuna search around the winning binary pipeline."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from time import perf_counter
import zlib

import numpy as np

from fido_pipeline.evaluation import FidoHomographyEvaluator

from .models import BenchmarkCase
from .recipes import RecipeRegistry, RecipeSpecification
from .recorder import json_safe
from .runner import compact_diagnostics, environment_metadata


class MaskRegistrationHPO:
    """Optimize official mean AUC on a fixed subset under several RNG seeds."""

    def __init__(
        self,
        cases: tuple[BenchmarkCase, ...] | list[BenchmarkCase],
        *,
        roma_repository: str | Path,
        output_directory: str | Path,
        device: str = "auto",
        repetitions: tuple[int, ...] = (17, 29, 43),
        sampler_seed: int = 2026,
        study_name: str = "binary_union_refinement_tpe",
        selection_metadata: dict | None = None,
    ) -> None:
        if not cases or not repetitions:
            raise ValueError("HPO requires cases and at least one repetition seed")
        self.cases = tuple(cases)
        self.roma_repository = Path(roma_repository)
        self.output = Path(output_directory)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.repetitions = tuple(map(int, repetitions))
        self.sampler_seed = int(sampler_seed)
        self.study_name = study_name
        self.selection_metadata = dict(selection_metadata or {})
        self.evaluator = FidoHomographyEvaluator(
            maximum_auc_threshold_px=20, pass_thresholds=(10, 20)
        )
        self.matcher_cache = {}

    def optimize(self, *, trials: int = 100, timeout_seconds: float | None = None):
        import optuna

        sampler = optuna.samplers.TPESampler(
            seed=self.sampler_seed, multivariate=True, group=True,
            n_startup_trials=min(12, max(5, trials // 4)),
        )
        pruner = optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=1)
        storage = f"sqlite:///{(self.output / 'study.sqlite3').resolve()}"
        study = optuna.create_study(
            study_name=self.study_name,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            storage=storage,
            load_if_exists=True,
        )
        self._write_study_manifest(status="running", study=study)
        try:
            study.optimize(self._objective, n_trials=trials, timeout=timeout_seconds)
        finally:
            self._write_study_manifest(status="complete", study=study)
        return study

    def _objective(self, trial):
        import optuna

        specification = self._suggest(trial)
        registry = RecipeRegistry((specification,))
        pipeline = registry.build(
            specification.name,
            roma_repository=self.roma_repository,
            device=self.device,
            _matcher_cache=self.matcher_cache,
        )
        trial_directory = self.output / "trials" / f"trial_{trial.number:04d}"
        trial_directory.mkdir(parents=True, exist_ok=True)
        (trial_directory / "recipe.json").write_text(
            json.dumps(json_safe(specification.as_dict()), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        case_path = trial_directory / "cases.jsonl"
        auc_values, error_values, runtime_values, seed_summaries = [], [], [], []
        started = perf_counter()
        status = "complete"
        try:
            with case_path.open("w", encoding="utf-8") as records:
                for repetition_index, seed in enumerate(self.repetitions):
                    seed_auc = []
                    for case in self.cases:
                        effective_seed = seed + zlib.crc32(case.case_id.encode("utf-8"))
                        seed_everything(effective_seed)
                        case_started = perf_counter()
                        result = pipeline.register(case.pair)
                        evaluation = self.evaluator.evaluate(
                            result.homography,
                            reference_homography=case.reference_homography,
                            reference_points=case.reference_points,
                            source_points=case.source_points,
                        )
                        runtime_ms = (perf_counter() - case_started) * 1000
                        record = {
                            "trial": trial.number,
                            "case_id": case.case_id,
                            "seed": seed,
                            "success": result.success,
                            "runtime_ms": runtime_ms,
                            "method": result.method,
                            "final_homography": result.homography,
                            "initial_homography": None if result.initial is None else result.initial.homography,
                            "reference_homography": case.reference_homography,
                            "source_points": case.source_points,
                            "evaluation": evaluation,
                            "roma_median": (
                                None if result.correspondences is None else
                                result.correspondences.diagnostics.get("selected_median_confidence")
                            ),
                            "selected_augmentation": (
                                None if result.correspondences is None else
                                result.correspondences.diagnostics.get("selected_augmentation")
                            ),
                            "initial_diagnostics": (
                                None if result.initial is None else
                                compact_diagnostics(result.initial.diagnostics)
                            ),
                            "candidate_diagnostics": [
                                compact_diagnostics(candidate.diagnostics)
                                for candidate in result.candidates
                            ],
                        }
                        records.write(json.dumps(json_safe(record), sort_keys=True) + "\n")
                        records.flush()
                        seed_auc.append(evaluation.fido_auc)
                        auc_values.append(evaluation.fido_auc)
                        error_values.append(evaluation.mean_corner_error_px)
                        runtime_values.append(runtime_ms)
                    seed_summaries.append({
                        "seed": seed,
                        "mean_auc": float(np.mean(seed_auc)),
                        "evaluations": len(seed_auc),
                    })
                    print(
                        f"[HPO trial={trial.number:04d} seed={seed}] "
                        f"cases={len(seed_auc)} mean_auc={np.mean(seed_auc):.4f} "
                        f"combined_auc={np.mean(auc_values):.4f}",
                        flush=True,
                    )
                    trial.report(float(np.mean(auc_values)), step=repetition_index + 1)
                    if trial.should_prune():
                        status = "pruned"
                        raise optuna.TrialPruned()
        except optuna.TrialPruned:
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            summary = self._trial_summary(
                trial, specification, status, auc_values, error_values,
                runtime_values, seed_summaries, perf_counter() - started,
            )
            (trial_directory / "summary.json").write_text(
                json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with (self.output / "trials.jsonl").open("a", encoding="utf-8") as output:
                output.write(json.dumps(json_safe(summary), sort_keys=True) + "\n")
        return float(np.mean(auc_values))

    def _suggest(self, trial) -> RecipeSpecification:
        roma_setting = trial.suggest_categorical("roma_setting", ["turbo", "precise"])
        # Continuation space centered on the 50-trial winner. Parameter names,
        # categorical choices, log flags, and integer steps remain compatible
        # with the existing Optuna SQLite study.
        top_fraction = trial.suggest_float("top_fraction", 0.45, 0.90)
        reprojection = trial.suggest_float("reprojection_threshold_px", 16.0, 24.0)
        iterations = trial.suggest_int("dice_iterations", 180, 320, step=20)
        learning_rate = trial.suggest_float("dice_learning_rate", 0.32, 0.55)
        regularization = trial.suggest_float("dice_regularization", 1e-6, 1e-5, log=True)
        patience = trial.suggest_int("dice_early_stopping_patience", 10, 40, step=10)
        vessel_weight = trial.suggest_float("vessel_weight", 4.0, 8.0)
        return RecipeSpecification(
            name=f"hpo_trial_{trial.number:04d}",
            description="Optuna TPE trial around the winning binary-union recipe.",
            tier="hpo",
            representation="binary",
            roma_setting=roma_setting,
            roma_precise_confirmation=False,
            top_fraction=top_fraction,
            reprojection_threshold_px=reprojection,
            dice_optimization_shape=(512, 512),
            dice_iterations=iterations,
            dice_learning_rate=learning_rate,
            dice_regularization=regularization,
            dice_early_stopping_patience=patience,
            dice_class_weights=(
                ("vessels", vessel_weight), ("forceps", 1.0),
                ("endoilluminator", 0.5), ("cannula", 0.5),
            ),
            device=self.device,
        )

    @staticmethod
    def _trial_summary(
        trial, specification, status, auc, errors, runtimes, seed_summaries, elapsed
    ):
        error_array = np.asarray(errors, dtype=float)
        runtime_array = np.asarray(runtimes, dtype=float)
        return {
            "trial": trial.number, "status": status, "parameters": trial.params,
            "recipe": specification.as_dict(), "evaluations": len(auc),
            "seed_summaries": seed_summaries,
            "mean_auc": float(np.mean(auc)) if auc else None,
            "seed_auc_std": (
                float(np.std([row["mean_auc"] for row in seed_summaries]))
                if seed_summaries else None
            ),
            "pass_rate_10px": float(np.mean(error_array <= 10)) if len(errors) else None,
            "pass_rate_20px": float(np.mean(error_array <= 20)) if len(errors) else None,
            "median_error_px": float(np.median(error_array)) if len(errors) else None,
            "mean_runtime_ms": float(np.mean(runtime_array)) if len(runtimes) else None,
            "p95_runtime_ms": float(np.percentile(runtime_array, 95)) if len(runtimes) else None,
            "over_20_seconds": int(np.sum(runtime_array > 20_000)),
            "wall_runtime_seconds": elapsed,
        }

    def _write_study_manifest(self, *, status, study):
        completed = [
            trial for trial in study.trials
            if trial.value is not None and trial.state.name == "COMPLETE"
        ]
        manifest = {
            "status": status, "study_name": self.study_name,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "sampler": "Optuna TPESampler", "sampler_seed": self.sampler_seed,
            "repetition_seeds": self.repetitions, "case_count": len(self.cases),
            "selection": self.selection_metadata, "environment": environment_metadata(),
            "completed_trials": len(completed),
            "best_trial": None if not completed else study.best_trial.number,
            "best_value": None if not completed else study.best_value,
            "best_parameters": None if not completed else study.best_params,
        }
        (self.output / "study.json").write_text(
            json.dumps(json_safe(manifest), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def seed_everything(seed: int) -> None:
    seed = int(seed) % (2**32)
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
