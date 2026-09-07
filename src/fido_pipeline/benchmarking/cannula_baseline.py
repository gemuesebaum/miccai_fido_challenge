"""Arm C: the current production ``tool_only`` branch (CF heuristic tip-crop
-> RoMa v2 dense matching -> similarity-transform fit), run with STANDARD
production settings (no HPO -- "we ran HPO on the pipeline once it
completely failed") on cannula-only-masked inputs, as the fixed reference
point the new keypoint-ray pipeline (``keypoint_registration.hpo.
CannulaRegistrationHPO``) needs to actually beat.

Reuses ``EnsembleProbabilityCache``/``CachedProbabilityCase`` unchanged --
those already cache exactly what this needs (raw per-class ensemble
probabilities, both source_to_mask transforms, ground_truth) -- so this
module ONLY adds the cannula-only masking + ``ToolOnlyBranch.pipeline.
register()`` call + evaluation, nothing about probability computation
itself.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.mask_registration import MaskPair

from .pipeline_hpo import CachedProbabilityCase
from .recorder import json_safe


def cannula_only_mask(probability: np.ndarray, class_names: tuple[str, ...], *, threshold: float = 0.5) -> np.ndarray:
    """Zero every channel except ``cannula`` -- matches production's own
    default binarization threshold (``SemanticColorRepresentation``/
    ``FundusToolTipCropper``/``RegistrationEvidenceAnalyzer`` all default
    to 0.5), so this is "the same tool_only branch, fed a cannula-only
    scene" rather than a differently-thresholded variant of it."""
    probability = np.asarray(probability, np.float32)
    out = np.zeros_like(probability, dtype=np.float32)
    index = class_names.index("cannula")
    out[index] = (probability[index] >= threshold).astype(np.float32)
    return out


@dataclass(slots=True)
class CannulaToolOnlyBaseline:
    """Runs ONLY ``ToolOnlyBranch`` (bypassing ``RuleBasedMaskRegistrationPipeline``'s
    evidence-based branch selection entirely -- there is nothing to select
    between once every non-cannula channel is already zero) directly against
    each cached case's cannula-only mask pair.

    ``tool_only_branch`` is a ``ToolOnlyBranch`` built with every default
    left at its production value -- e.g.
    ``next(default_fido_pipeline_recipe(..., ...).tool_only for ...)`` or
    simply ``default_registration_branches(roma_repository=..., device=...)[7]``
    -- passed in rather than constructed here, so the caller's exact
    ensemble/roma/device wiring is unambiguous and this class never has an
    opinion about it.
    """

    tool_only_branch: object
    output: Path
    evaluator: FidoHomographyEvaluator = None
    threshold: float = 0.5

    def __post_init__(self) -> None:
        self.output = Path(self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        if self.evaluator is None:
            self.evaluator = FidoHomographyEvaluator(maximum_auc_threshold_px=20)

    def run(self, cases: tuple[CachedProbabilityCase, ...]) -> dict:
        records = []
        auc_values = []
        for index, case in enumerate(cases, 1):
            started = perf_counter()
            record = {"case_id": case.case_id, "scenario": case.scenario}
            try:
                fixed = cannula_only_mask(case.fundus_probability, case.class_names, threshold=self.threshold)
                moving = cannula_only_mask(case.oct_probability, case.class_names, threshold=self.threshold)
                pair = MaskPair(fixed=fixed, moving=moving, class_names=case.class_names, case_id=case.case_id)
                result = self.tool_only_branch.pipeline.register(pair)
                if not result.success:
                    record.update(auc=0.0, error_px=None, success=False, failure_reason=result.method)
                    records.append(record); auc_values.append(0.0)
                    continue
                source_homography = (
                    np.linalg.inv(case.fundus_source_to_mask) @ result.homography @ case.oct_source_to_mask
                )
                evaluation = self.evaluator.evaluate(
                    source_homography, reference_homography=case.reference_homography,
                )
                auc = float(evaluation.fido_auc)
                record.update(
                    auc=auc, error_px=float(evaluation.mean_corner_error_px), success=True,
                    runtime_ms=(perf_counter() - started) * 1000,
                )
            except Exception as error:  # noqa: BLE001 -- one bad case must not kill the whole baseline run
                record.update(auc=0.0, error_px=None, success=False, failure_reason=repr(error))
            records.append(record); auc_values.append(record["auc"])
            print(f"[TOOL_ONLY BASELINE] {index}/{len(cases)} {case.case_id} auc={record['auc']:.3f}", flush=True)

        summary = {
            "mean_auc": float(np.mean(auc_values)) if auc_values else 0.0,
            "success_rate": float(np.mean([r["success"] for r in records])) if records else 0.0,
            "case_count": len(records), "cases": records,
        }
        (self.output / "tool_only_baseline.json").write_text(
            json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n"
        )
        with (self.output / "tool_only_baseline_cases.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id", "scenario", "success", "auc", "error_px", "failure_reason"])
            for record in records:
                writer.writerow([
                    record["case_id"], record["scenario"], record["success"], record["auc"],
                    record.get("error_px"), record.get("failure_reason", ""),
                ])
        return summary
