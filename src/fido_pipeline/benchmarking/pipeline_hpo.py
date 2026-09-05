"""Stratified HPO for the production ensemble registration pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
from time import perf_counter
import zlib

import numpy as np

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.mask_registration import (
    MaskPair, RegistrationEvidenceAnalyzer, RuleBasedMaskRegistrationPipeline,
    VesselFirstRegistrationPolicy,
)
from fido_pipeline.matching import RoMaV2Matcher
from fido_pipeline.training import ToolObjectConsistencyPostprocessor

from .hpo import seed_everything
from .recorder import json_safe


@dataclass(frozen=True, slots=True)
class CachedProbabilityCase:
    case_id: str
    scenario: str
    fundus_probability: np.ndarray
    oct_probability: np.ndarray
    fundus_source_to_mask: np.ndarray
    oct_source_to_mask: np.ndarray
    reference_homography: np.ndarray
    class_names: tuple[str, ...]


class ErrorQuintileScenarioSampler:
    """Rank cases into five error strata and balance scenarios within each."""

    def __init__(self, benchmark_cases: str | Path, *, seed: int = 17) -> None:
        self.path = Path(benchmark_cases)
        self.seed = int(seed)

    def select(self, per_quintile: int = 15) -> tuple[tuple[str, ...], dict]:
        if not 10 <= int(per_quintile) <= 20:
            raise ValueError("per_quintile must be in [10, 20]")
        rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        if len(rows) < 5 * per_quintile:
            raise ValueError("benchmark does not contain enough cases for the requested cohort")
        rows.sort(key=lambda row: float(row["final_evaluation"]["mean_corner_error_px"]))
        strata = np.array_split(np.asarray(rows, dtype=object), 5)
        rng = random.Random(self.seed)
        selected, details = [], []
        global_counts: Counter[str] = Counter()
        for quintile, values in enumerate(strata, 1):
            groups: dict[str, list[dict]] = defaultdict(list)
            for row in values.tolist():
                groups[str(row["scenario"])].append(row)
            for group in groups.values():
                rng.shuffle(group)
            chosen = []
            while len(chosen) < per_quintile:
                available = [name for name, group in groups.items() if group]
                if not available:
                    break
                minimum = min(global_counts[name] for name in available)
                candidates = [name for name in available if global_counts[name] == minimum]
                scenario = rng.choice(candidates)
                row = groups[scenario].pop()
                chosen.append(row); global_counts[scenario] += 1
            selected.extend(row["case_id"] for row in chosen)
            details.append({
                "quintile": quintile, "count": len(chosen),
                "scenario_counts": dict(Counter(row["scenario"] for row in chosen)),
                "error_min_px": float(values[0]["final_evaluation"]["mean_corner_error_px"]),
                "error_max_px": float(values[-1]["final_evaluation"]["mean_corner_error_px"]),
            })
        return tuple(selected), {
            "source": str(self.path), "seed": self.seed,
            "per_quintile": per_quintile, "case_count": len(selected),
            "scenario_counts": dict(global_counts), "quintiles": details,
        }


class EnsembleProbabilityCache:
    """Compute raw ensemble probabilities once and store them on job-local SSD."""

    def __init__(self, pipeline, dataset, directory: str | Path) -> None:
        self.pipeline = pipeline
        self.dataset = dataset
        self.directory = Path(directory)

    def materialize(self, case_ids) -> tuple[CachedProbabilityCase, ...]:
        self.directory.mkdir(parents=True, exist_ok=True)
        references = {item.case_id: item for item in self.dataset.references}
        cases = []
        for index, case_id in enumerate(case_ids, 1):
            target = self.directory / f"{case_id}.npz"
            if not target.is_file():
                case = self.dataset.load(references[case_id])
                fundus_probability, fundus_transform = self._raw(
                    self.pipeline.fundus_mask_provider, case.microscope_image,
                )
                oct_probability, oct_transform = self._raw(
                    self.pipeline.oct_mask_provider, case.oct_volume,
                )
                np.savez_compressed(
                    target, fundus_probability=fundus_probability.astype(np.float16),
                    oct_probability=oct_probability.astype(np.float16),
                    fundus_source_to_mask=fundus_transform,
                    oct_source_to_mask=oct_transform,
                    reference_homography=case.ground_truth,
                    class_names=np.asarray(self.pipeline.fundus_mask_provider.providers[0].output_class_names),
                    scenario=np.asarray(references[case_id].scenario),
                )
            cases.append(self._load(target, case_id))
            print(f"[PROBABILITY CACHE] {index}/{len(case_ids)} {case_id}", flush=True)
        return tuple(cases)

    @staticmethod
    def _raw(composite, source):
        probabilities = []
        transform = None
        for provider in composite.providers:
            probability, _ = provider.predict_raw_probability(source)
            probabilities.append(probability)
            current = provider._resolve_source_to_mask(source, probability.shape[-2:])
            if transform is not None and not np.allclose(transform, current):
                raise ValueError("specialist source-to-mask transforms disagree")
            transform = current
        return np.maximum.reduce(probabilities), np.asarray(transform, np.float64)

    @staticmethod
    def _load(path, case_id):
        with np.load(path) as data:
            return CachedProbabilityCase(
                case_id=case_id, scenario=str(data["scenario"]),
                fundus_probability=data["fundus_probability"].astype(np.float32),
                oct_probability=data["oct_probability"].astype(np.float32),
                fundus_source_to_mask=data["fundus_source_to_mask"],
                oct_source_to_mask=data["oct_source_to_mask"],
                reference_homography=data["reference_homography"],
                class_names=tuple(map(str, data["class_names"].tolist())),
            )


class ProductionPipelineHPO:
    """Optimize approved registration/crop/threshold knobs on cached masks."""

    BASELINE = {
        "dice_learning_rate": 0.32754202294095824,
        "dice_iterations": 320,
        "dice_regularization": 1.1968164986297455e-6,
        "dice_early_stopping_patience": 30,
        "tool_guided_crop_size": 512, "tool_only_crop_size": 256,
        "vessel_threshold": .5, "ilm_threshold": .5, "tool_union_threshold": .5,
    }

    def __init__(self, cases, *, output: str | Path, roma_repository: str | Path,
                 device: str = "auto", seed: int = 17, cohort_metadata=None,
                 repetitions: tuple[int, ...] = (17, 29, 43)) -> None:
        if not repetitions:
            raise ValueError("at least one repetition seed is required")
        self.cases = tuple(cases)
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.roma_repository = Path(roma_repository)
        self.device = device; self.seed = int(seed)
        self.repetitions = tuple(map(int, repetitions))
        self.cohort_metadata = dict(cohort_metadata or {})
        self.evaluator = FidoHomographyEvaluator(maximum_auc_threshold_px=20)
        self.matcher = RoMaV2Matcher(
            repository=self.roma_repository, setting="turbo",
            num_correspondences=2_000, balanced_sampling=True,
        )

    def run(self, trials: int = 60):
        """Run until ``trials`` COMPLETE trials exist in total, not ``trials``
        more on top of whatever is already there. Resuming this call against
        the same ``--output`` (same ``study.sqlite3``) -- e.g. after a SLURM
        job hit its time limit mid-run -- therefore just tops up to the same
        target instead of overshooting it, with no special-casing needed by
        the caller."""
        import optuna
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed),
            # Optuna's default MedianPruner starts comparing at case index 1
            # with no warmup, against a median built from only a handful of
            # completed trials -- it prunes almost every trial within its
            # first couple of cases, effectively disabling exploration. Each
            # trial is cheap here (~2 minutes over 75 cached-probability
            # cases), so there's no real need for pruning at all.
            pruner=optuna.pruners.NopPruner(),
            study_name="production_pipeline_hpo",
            storage=f"sqlite:///{(self.output / 'study.sqlite3').resolve()}",
            load_if_exists=True,
        )
        if not study.trials:
            study.enqueue_trial(self.BASELINE)
        completed = sum(
            1 for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
        )
        remaining = max(0, int(trials) - completed)
        print(
            f"[HPO] {completed}/{trials} trials already complete; running {remaining} more",
            flush=True,
        )
        if remaining:
            study.optimize(self._objective, n_trials=remaining, gc_after_trial=True)
        self._write_trials_csv(study)
        completed = sum(
            1 for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
        )
        result = {
            "best_value": study.best_value, "best_trial": study.best_trial.number,
            "best_parameters": study.best_params, "completed_trials": completed,
            "target_trials": int(trials), "finished": completed >= int(trials),
            "cohort": self.cohort_metadata, "search_space": self.search_space(),
        }
        (self.output / "summary.json").write_text(
            json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n"
        )
        return result

    def _write_trials_csv(self, study) -> None:
        """Optuna's own ``trials_dataframe()`` requires pandas, which isn't
        part of this project's dependencies -- write the same information
        directly instead."""
        parameter_names = sorted({name for trial in study.trials for name in trial.params})
        with (self.output / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "number", "state", "value", "datetime_start", "datetime_complete", *parameter_names,
            ])
            for trial in study.trials:
                writer.writerow([
                    trial.number, trial.state.name, trial.value,
                    trial.datetime_start, trial.datetime_complete,
                    *(trial.params.get(name) for name in parameter_names),
                ])

    def _objective(self, trial):
        parameters = {
            "dice_learning_rate": trial.suggest_float("dice_learning_rate", .05, .5, log=True),
            "dice_iterations": trial.suggest_int("dice_iterations", 80, 400),
            "dice_regularization": trial.suggest_float("dice_regularization", 1e-7, 1e-4, log=True),
            "dice_early_stopping_patience": trial.suggest_int("dice_early_stopping_patience", 15, 50),
            "tool_guided_crop_size": trial.suggest_categorical("tool_guided_crop_size", [384, 512, 640, 768]),
            "tool_only_crop_size": trial.suggest_categorical("tool_only_crop_size", [192, 256, 320, 384]),
            "vessel_threshold": trial.suggest_float("vessel_threshold", .30, .65),
            "ilm_threshold": trial.suggest_float("ilm_threshold", .30, .70),
            "tool_union_threshold": trial.suggest_float("tool_union_threshold", .25, .60),
        }
        # Repeated under several RNG seeds (matching MaskRegistrationHPO's
        # convention -- see hpo.py) rather than evaluated once: RoMa's
        # balanced correspondence sampling is stochastic, so a single pass
        # per trial can't tell a genuinely better configuration from one
        # that just drew a lucky set of correspondences.
        registration = self._registration(parameters)
        repetition_summaries = []
        overall_auc = []
        for repetition_index, seed in enumerate(self.repetitions):
            auc, records = [], []
            for case in self.cases:
                started = perf_counter()
                effective_seed = seed + zlib.crc32(case.case_id.encode("utf-8"))
                seed_everything(effective_seed)
                fixed = self._mask(case.fundus_probability, case.class_names, parameters)
                moving = self._mask(case.oct_probability, case.class_names, parameters)
                result = registration.register(MaskPair(
                    fixed=fixed, moving=moving, class_names=case.class_names, case_id=case.case_id,
                    metadata={"scenario": case.scenario},
                ))
                source_h = (
                    np.linalg.inv(case.fundus_source_to_mask) @ result.homography @
                    case.oct_source_to_mask
                )
                evaluation = self.evaluator.evaluate(
                    source_h, reference_homography=case.reference_homography,
                )
                auc.append(evaluation.fido_auc)
                records.append({
                    "case_id": case.case_id, "scenario": case.scenario, "seed": seed,
                    "auc": evaluation.fido_auc,
                    "error_px": evaluation.mean_corner_error_px,
                    "pipeline_success": bool(result.success),
                    "runtime_ms": (perf_counter() - started) * 1000,
                })
            overall_auc.extend(auc)
            repetition_summaries.append({
                "seed": seed, "mean_auc": float(np.mean(auc)), "cases": records,
            })
            trial.report(float(np.mean(overall_auc)), repetition_index + 1)
        summary = {
            "trial": trial.number, "parameters": parameters,
            "mean_auc": float(np.mean(overall_auc)),
            "seed_auc_std": float(np.std([row["mean_auc"] for row in repetition_summaries])),
            "repetitions": repetition_summaries,
        }
        (self.output / f"trial_{trial.number:04d}.json").write_text(
            json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n"
        )
        return float(np.mean(overall_auc))

    def _registration(self, parameters):
        # Lazy import: fido_pipeline.deployment imports back from this
        # package (resolve_device), so importing it at module scope would
        # create a circular import.
        from fido_pipeline.deployment.pipeline_recipe import default_registration_branches

        branches = default_registration_branches(
            roma_repository=self.roma_repository, device=self.device, matcher=self.matcher,
            dice_learning_rate=parameters["dice_learning_rate"],
            dice_iterations=parameters["dice_iterations"],
            dice_regularization=parameters["dice_regularization"],
            dice_early_stopping_patience=parameters["dice_early_stopping_patience"],
            tool_guided_crop_size=parameters["tool_guided_crop_size"],
            tool_only_crop_size=parameters["tool_only_crop_size"],
        )
        return RuleBasedMaskRegistrationPipeline(
            VesselFirstRegistrationPolicy((*branches,)),
            evidence_analyzer=RegistrationEvidenceAnalyzer(), verbose=False,
            # tool_only/generic_tool_fallback already fit their final answer
            # directly (similarity estimator inside default_registration_branches)
            # -- no separate follow-up refinement pass, matching
            # default_fido_pipeline_recipe's identical override.
            refine_tool_only="never", follow_up_refiner=None,
        )

    @staticmethod
    def _mask(probability, class_names, parameters):
        probability = np.asarray(probability, np.float32).copy()
        mask = np.zeros_like(probability, dtype=bool)
        if "vessels" in class_names:
            index = class_names.index("vessels")
            mask[index] = probability[index] >= parameters["vessel_threshold"]
        if "ilm" in class_names:
            index = class_names.index("ilm")
            mask[index] = probability[index] >= parameters["ilm_threshold"]
        tool_names = ("forceps", "endoilluminator", "cannula")
        tool_indices = tuple(class_names.index(name) for name in tool_names if name in class_names)
        if tool_indices:
            resolved = ToolObjectConsistencyPostprocessor(
                tool_indices, foreground_threshold=parameters["tool_union_threshold"],
                discovery_dilation_radius_px=8,
            )(probability)
            mask[np.asarray(tool_indices)] = resolved[np.asarray(tool_indices)] > 0
        return mask.astype(np.float32)

    @staticmethod
    def search_space():
        return {
            "dice_learning_rate": [0.05, 0.5, "log"], "dice_iterations": [80, 400],
            "dice_regularization": [1e-7, 1e-4, "log"],
            "dice_early_stopping_patience": [15, 50],
            "tool_guided_crop_size": [384, 512, 640, 768],
            "tool_only_crop_size": [192, 256, 320, 384],
            "vessel_threshold": [.30, .65], "ilm_threshold": [.30, .70],
            "tool_union_threshold": [.25, .60],
        }
