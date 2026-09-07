"""Optuna TPE-based HPO for the cannula keypoint-ray registration pipeline.

Mirrors ``fido_pipeline.benchmarking.pipeline_hpo.ProductionPipelineHPO``'s
own conventions (TPE sampler, ``NopPruner``, a SQLite-persisted resumable
study, a pinned baseline as trial 0, a ``trials.csv`` export) applied to
this package's ``precompute()``/``finish()`` split instead: segmentation and
keypoint extraction (``ToolKeypointRegistrationPipeline.precompute()``) are
parameter-independent and run exactly once per case beforehand (see
``PrecomputedCaseCache``); each trial only re-runs the cheap tip-definition
-> ray-estimation -> registration -> gradient-refinement -> evaluation
chain (``finish()`` plus ``GradientTverskyRefiner``) over the cached cases.

Search space (narrowed to what was agreed on -- see this module's own
tests/notebook for the earlier, wider exploration that motivated dropping
the rest):

- ``tip_correction_radius_px``: ``CorrectedTipDefiner.smoothing_radius_px``,
  categorical over ``{0, 1, 2, 3, 4}`` -- applied identically to CF and OCT.
- ``ray_radius_px``: ``MaskRadiusRayEstimator.radius_px`` (the only ray
  estimator considered here -- ``skeleton_radius``/``skeleton_walk`` were
  ruled out earlier), categorical over ``{32, 64, 128, 256, 512}``.
- ``registration_freedom``: the grid search's own base freedom, categorical
  over ``{none, translation, rotation}`` -- ``both`` (joint translation+
  rotation grid search) is deliberately NOT offered here; the gradient
  refiner below is the joint (translation, rotation, scale) search instead,
  applied on top of whichever single-dimension grid-search fit was found.
  ``translation_range_px``/``rotation_range_deg`` are then suggested only
  when the matching freedom is active (conditional search space).
- ``gradient_preset``: which of ``GRADIENT_PRESETS`` (low/medium/high
  wiggle room) the always-applied ``GradientTverskyRefiner`` uses.

``score_mode='precision_recall'`` with ``alpha=beta=0.5`` (equal precision/
recall weight) is fixed, not swept, in both the grid-search registrar and
the gradient refiner -- see ``TipAxisTverskyRegistrar``'s own docstring for
why this scoring mode was chosen over plain Tversky once CF/OCT mask
extents turned out to differ substantially.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

from .gradient_refinement import GradientTverskyRefiner
from .pipeline import PrecomputedCase, compose_source_homography
from .ray import MaskRadiusRayEstimator
from .registration import TipAxisTverskyRegistrar
from .tip_definition import CorrectedTipDefiner

SCORE_ALPHA = 0.5
SCORE_BETA = 0.5
SCORE_MODE = "precision_recall"

TIP_CORRECTION_RADII_PX = (0, 1, 2, 3, 4)
RAY_RADII_PX = (32, 64, 128, 256, 512)
REGISTRATION_FREEDOMS = ("none", "translation", "rotation")

# (translation_radius_px, rotation_range_deg, scale_range_ratio) -- the
# gradient refiner's own joint trust region, always applied on top of the
# grid search's fit (see this module's own docstring for why "both" was
# dropped from the grid search itself in favor of this).
GRADIENT_PRESETS = {
    "low": (3.0, 3.0, 0.05),
    "medium": (8.0, 8.0, 0.15),
    "high": (20.0, 15.0, 0.35),
}
GRADIENT_STEPS = 60  # 200 (the class default) converges to the same score in practice for this 4-parameter
# problem -- measured 12.5s/case at 200 steps vs 3.2s/case at 60 (identical score to 4dp), and this
# runs once per case on EVERY trial, so the 200-step default alone would have made 300 trials infeasible.

# The registrar's own (scale[, shift][, dtheta]) grid only needs to land in
# the right neighborhood -- GradientTverskyRefiner (always applied right
# after, see _objective below) does the actual precise joint optimization,
# so a fine multi-hundred-point grid here is pure waste, not extra
# precision: measured 83s/case at the class defaults (scale_grid_size=600,
# anchor_slide_grid_size=41) vs 0.18s/case at these coarse values, both
# reaching the same score on a synthetic sanity check -- the 460x
# difference is what made a single HPO trial take longer than the entire
# planned 300-trial budget.
REGISTRAR_SCALE_GRID_SIZE = 25
REGISTRAR_ANCHOR_SLIDE_GRID_SIZE = 9
REGISTRAR_ROTATION_GRID_SIZE = 7
# The class default (0.1, 30.0) is wide enough that, on real (not perfectly
# axis-estimated) masks, the search can find a degenerate "cheat": blow the
# OCT mask up 12-19x until it coincidentally blankets enough of the CF mask
# to score 0.6-0.8 on precision/recall while being physically nonsensical
# (measured 500-5000px corner error at that "score"). CF is 1024px vs OCT's
# 512px working canvas, so the true scale should be roughly 2-4x -- this
# bound still gives real margin around that without leaving the cheat
# reachable.
REGISTRAR_SCALE_SEARCH_BOUNDS = (0.5, 6.0)


class PrecomputedCaseCache:
    """One pickle per case under ``directory`` -- ``PrecomputedCase`` is a
    plain dataclass of numpy arrays and other plain dataclasses (see
    ``results.py``/``deployment.MaskPrediction``), no loaded model/torch
    state, so pickling it is safe and avoids re-running segmentation +
    keypoint extraction (the expensive, parameter-independent part of every
    trial) on every resumed HPO run."""

    def __init__(self, pipeline, dataset, directory: str | Path) -> None:
        self.pipeline = pipeline
        self.dataset = dataset
        self.directory = Path(directory)

    def materialize(self, case_ids) -> tuple[PrecomputedCase, ...]:
        self.directory.mkdir(parents=True, exist_ok=True)
        references = {ref.case_id: ref for ref in self.dataset.references}
        cases = []
        for index, case_id in enumerate(case_ids, 1):
            target = self.directory / f"{case_id}.pkl"
            if not target.is_file():
                case = self.dataset.load(references[case_id])
                precomputed = self.pipeline.precompute(case)
                with target.open("wb") as handle:
                    pickle.dump(precomputed, handle)
            with target.open("rb") as handle:
                cases.append(pickle.load(handle))
            print(f"[PRECOMPUTE CACHE] {index}/{len(case_ids)} {case_id}", flush=True)
        return tuple(cases)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


@dataclass(slots=True)
class CannulaRegistrationHPO:
    """Optimize the cannula pipeline's tip-correction/ray-radius/registration-
    freedom/gradient-refinement knobs against cached ``PrecomputedCase``s.

    ``pipeline`` is any ``ToolKeypointRegistrationPipeline`` instance (e.g.
    from ``cannula.build_pipeline()``) -- its own configured
    ``cf_tip_definer``/``ray_estimator``/``registrar`` are irrelevant here
    (every trial passes its own via ``finish()``'s override kwargs), it is
    only used for ``.finish()`` itself (a plain function of
    ``(precomputed, overrides)``, doesn't touch segmentation/keypoint
    extraction) and its configured ``.evaluator``.
    """

    cases: tuple[PrecomputedCase, ...]
    pipeline: object
    output: Path
    seed: int = 17
    cohort_metadata: dict = None

    BASELINE = {
        "tip_correction_radius_px": 0,
        "ray_radius_px": 128,
        "registration_freedom": "translation",
        "translation_range_px": 10.0,
        "gradient_preset": "low",
    }

    def __post_init__(self) -> None:
        self.output = Path(self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.cohort_metadata = dict(self.cohort_metadata or {})

    def run(self, trials: int = 300):
        """Tops up to ``trials`` COMPLETE trials total -- resuming against the
        same ``--output`` (same ``study.sqlite3``) continues, it never
        overshoots or restarts, matching ``ProductionPipelineHPO.run``."""
        import optuna

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed),
            pruner=optuna.pruners.NopPruner(),
            study_name="cannula_registration_hpo",
            storage=f"sqlite:///{(self.output / 'study.sqlite3').resolve()}",
            load_if_exists=True,
        )
        if not study.trials:
            study.enqueue_trial(self.BASELINE)
        completed = sum(1 for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE)
        remaining = max(0, int(trials) - completed)
        print(f"[HPO] {completed}/{trials} trials already complete; running {remaining} more", flush=True)
        if remaining:
            study.optimize(self._objective, n_trials=remaining, gc_after_trial=True)
        self._write_trials_csv(study)
        completed = sum(1 for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE)
        result = {
            "best_value": study.best_value, "best_trial": study.best_trial.number,
            "best_parameters": study.best_params, "completed_trials": completed,
            "target_trials": int(trials), "finished": completed >= int(trials),
            "cohort": self.cohort_metadata, "search_space": self.search_space(),
        }
        (self.output / "summary.json").write_text(json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n")
        return result

    def _write_trials_csv(self, study) -> None:
        parameter_names = sorted({name for trial in study.trials for name in trial.params})
        with (self.output / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["number", "state", "value", "datetime_start", "datetime_complete", *parameter_names])
            for trial in study.trials:
                writer.writerow([
                    trial.number, trial.state.name, trial.value,
                    trial.datetime_start, trial.datetime_complete,
                    *(trial.params.get(name) for name in parameter_names),
                ])

    def _objective(self, trial) -> float:
        tip_correction_radius_px = trial.suggest_categorical("tip_correction_radius_px", TIP_CORRECTION_RADII_PX)
        ray_radius_px = trial.suggest_categorical("ray_radius_px", RAY_RADII_PX)
        registration_freedom = trial.suggest_categorical("registration_freedom", REGISTRATION_FREEDOMS)
        translation_range_px = (
            trial.suggest_float("translation_range_px", 5.0, 30.0)
            if registration_freedom == "translation" else 0.0
        )
        rotation_range_deg = (
            trial.suggest_float("rotation_range_deg", 2.0, 20.0)
            if registration_freedom == "rotation" else 0.0
        )
        gradient_preset = trial.suggest_categorical("gradient_preset", tuple(GRADIENT_PRESETS))

        parameters = {
            "tip_correction_radius_px": tip_correction_radius_px, "ray_radius_px": ray_radius_px,
            "registration_freedom": registration_freedom, "translation_range_px": translation_range_px,
            "rotation_range_deg": rotation_range_deg, "gradient_preset": gradient_preset,
        }

        tip_definer = CorrectedTipDefiner(smoothing_radius_px=float(tip_correction_radius_px))
        ray_estimator = MaskRadiusRayEstimator(radius_px=float(ray_radius_px))
        registrar = TipAxisTverskyRegistrar(
            tversky_alpha=SCORE_ALPHA, tversky_beta=SCORE_BETA, score_mode=SCORE_MODE,
            anchor_slide_bound_px=translation_range_px, rotation_range_deg=rotation_range_deg,
            scale_grid_size=REGISTRAR_SCALE_GRID_SIZE, anchor_slide_grid_size=REGISTRAR_ANCHOR_SLIDE_GRID_SIZE,
            rotation_grid_size=REGISTRAR_ROTATION_GRID_SIZE, scale_search_bounds=REGISTRAR_SCALE_SEARCH_BOUNDS,
        )
        translation_radius_px, gradient_rotation_range_deg, scale_range_ratio = GRADIENT_PRESETS[gradient_preset]
        gradient_refiner = GradientTverskyRefiner(
            translation_radius_px=translation_radius_px, rotation_range_deg=gradient_rotation_range_deg,
            scale_range_ratio=scale_range_ratio, tversky_alpha=SCORE_ALPHA, tversky_beta=SCORE_BETA,
            score_mode=SCORE_MODE, steps=GRADIENT_STEPS,
        )

        records = []
        auc_values = []
        for precomputed in self.cases:
            started = perf_counter()
            record = {"case_id": precomputed.case_id}
            try:
                result = self.pipeline.finish(
                    precomputed, cf_tip_definer=tip_definer, cf_ray_estimator=ray_estimator,
                    oct_tip_definer=tip_definer, oct_ray_estimator=ray_estimator, registrar=registrar,
                )
            except Exception as error:  # noqa: BLE001 -- a bad trial must not kill the whole study
                record.update(auc=0.0, error_px=None, success=False, failure_reason=repr(error))
                records.append(record); auc_values.append(0.0)
                continue

            if not result.success or result.fit is None:
                record.update(auc=0.0, error_px=None, success=False, failure_reason=result.failure_reason)
                records.append(record); auc_values.append(0.0)
                continue

            refined = gradient_refiner.refine(result.fit, result.cf, result.oct)
            homography = compose_source_homography(result.cf, result.oct, refined.homography)
            evaluation = self.pipeline.evaluator.evaluate(homography, reference_homography=precomputed.ground_truth)
            auc = float(evaluation.fido_auc)
            record.update(
                auc=auc, error_px=float(evaluation.mean_corner_error_px), success=True,
                runtime_ms=(perf_counter() - started) * 1000,
            )
            records.append(record); auc_values.append(auc)

        mean_auc = float(np.mean(auc_values)) if auc_values else 0.0
        summary = {"trial": trial.number, "parameters": parameters, "mean_auc": mean_auc, "cases": records}
        (self.output / f"trial_{trial.number:04d}.json").write_text(
            json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n"
        )
        return mean_auc

    @staticmethod
    def search_space():
        return {
            "tip_correction_radius_px": list(TIP_CORRECTION_RADII_PX),
            "ray_radius_px": list(RAY_RADII_PX),
            "registration_freedom": list(REGISTRATION_FREEDOMS),
            "translation_range_px": [5.0, 30.0], "rotation_range_deg": [2.0, 20.0],
            "gradient_preset": list(GRADIENT_PRESETS),
        }
