"""Two questions about a completed challenge benchmark run:

1. Does Dice refinement have a net positive or negative effect on corner
   error? Every registration branch bakes in a fixed refiner at construction
   time (see ``fido_pipeline.deployment.pipeline_recipe``), so within one run
   "Dice applied" and "Dice skipped" are different branches, not a controlled
   toggle -- ``RefinementEffectAnalyzer`` reports that observational split
   (explicitly caveated) plus, when a run's diagnostics recorded the
   cross-cutting tool-only follow-up refinement decision, the closest thing
   to a same-branch A/B available from one run. ``paired_case_comparison``
   is the tool for a *true* A/B: run the benchmark twice with only the
   refiner toggled (same ``case_id``s, different ``recipe``), then compare.
2. For cases that are currently failing (>20 px), how far off is the
   predicted homography from ground truth, per TRANSFORM PARAMETER (not raw
   pixels)? ``decompose_homography_delta`` factors the residual homography
   ``H_gt @ inv(H_pred)`` into translation/rotation/scale/shear/perspective;
   ``PSORangeAnalyzer`` reports the percentile of each that should size a
   PSO search range on that parameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from .analysis import _nested, load_records


class RefinementEffectAnalyzer:
    """Does Dice refinement correlate with lower or higher corner error?"""

    def __init__(self, source: str | Path | Iterable[dict]) -> None:
        self.records = load_records(source) if isinstance(source, (str, Path)) else list(source)
        if not self.records:
            raise ValueError("benchmark run contains no records")

    @staticmethod
    def _dice_applied(row: dict) -> bool:
        method = row.get("registration_method") or row.get("method") or ""
        return "dice" in method

    @staticmethod
    def _error(row: dict) -> float:
        return float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))

    def by_method_table(self, recipe: str | None = None) -> list[dict]:
        """Split by whether the SELECTED method included Dice refinement.

        Confounded with branch: a branch only carries a Dice refiner because
        its evidence (adequate bilateral vessels/ILM) qualified it for one
        -- so this compares "cases good enough to get Dice" against "cases
        that weren't", not the causal effect of Dice alone. See
        ``paired_case_comparison`` for an unconfounded comparison.

        Reports the median alongside the mean because a single numerically
        divergent homography fit (billions of pixels off) can otherwise
        dominate the mean and make it meaningless -- prefer the median when
        judging net effect.
        """
        rows = self._rows(recipe)
        output = []
        for applied in (True, False):
            members = [row for row in rows if self._dice_applied(row) == applied]
            if not members:
                continue
            errors = np.asarray([self._error(row) for row in members])
            finite = errors[np.isfinite(errors)]
            output.append({
                "dice_applied": applied, "cases": len(members),
                "branches": sorted({_nested(row, "adaptive_trace", "branch") for row in members}),
                "mean_error_px": float(finite.mean()) if len(finite) else None,
                "median_error_px": float(np.median(finite)) if len(finite) else None,
                "p90_error_px": float(np.percentile(finite, 90)) if len(finite) else None,
                "within_20px_rate": float(np.mean(errors <= 20)),
                "mean_auc": float(np.mean([_nested(row, "final_evaluation", "fido_auc", default=0.0) for row in members])),
            })
        return output

    def tool_only_followup_table(self, recipe: str | None = None) -> list[dict]:
        """Same branch (tool-only initial fit), Dice follow-up applied or skipped.

        Populated only when the recipe used ``refine_tool_only='auto'`` or
        ``'always'`` (see ``AdaptiveMaskRegistrationPipeline``) -- with
        ``'never'`` every row has ``tool_only_matching_then_bilateral_refinement
        =False`` and this table has one row. Still confounded (the 'auto'
        gate itself depends on ILM being active), but same branch either way.
        """
        rows = self._rows(recipe)
        output = []
        for applied in (True, False):
            members = [
                row for row in rows
                if _nested(row, "registration_diagnostics", "adaptive_registration", "branch") in ("tool_only", "generic_tool_fallback")
                and self._followup_applied(row) == applied
            ]
            if not members:
                continue
            errors = np.asarray([self._error(row) for row in members])
            finite = errors[np.isfinite(errors)]
            output.append({
                "followup_dice_applied": applied, "cases": len(members),
                "mean_error_px": float(finite.mean()) if len(finite) else None,
                "median_error_px": float(np.median(finite)) if len(finite) else None,
                "within_20px_rate": float(np.mean(errors <= 20)),
            })
        return output

    def plot_error_by_method(self, recipe: str | None = None, *, figsize=(8, 5)):
        table = self.by_method_table(recipe)
        figure, axis = plt.subplots(figsize=figsize)
        labels = ["Dice applied" if row["dice_applied"] else "No Dice" for row in table]
        axis.bar(labels, [row["median_error_px"] or 0.0 for row in table])
        for index, row in enumerate(table):
            axis.text(index, (row["median_error_px"] or 0.0) + .5, f"n={row['cases']}", ha="center")
        axis.set(
            title="Median corner error by selected method (observational)",
            ylabel="Median corner error [px] (robust to divergent outliers)",
        )
        axis.grid(axis="y", alpha=.2)
        figure.tight_layout(); return figure

    @staticmethod
    def _followup_applied(row: dict) -> bool:
        return bool(_nested(row, "pipeline_diagnostics", "tool_only_matching_then_bilateral_refinement", default=False))

    def _rows(self, recipe):
        rows = self.records if recipe is None else [row for row in self.records if row["recipe"] == recipe]
        if not rows:
            raise KeyError(f"no records for recipe {recipe!r}")
        return rows


def paired_case_comparison(
    source_a: str | Path | Iterable[dict], source_b: str | Path | Iterable[dict],
    *, label_a: str = "A", label_b: str = "B",
) -> dict:
    """Net effect of switching pipeline config on the SAME cases.

    Use this for a true A/B: run ``ChallengePipelineBenchmarkRunner`` twice
    with only the thing under test changed (e.g. ``follow_up_refiner=None``
    vs a real refiner) under two different ``recipe`` names, then pass both
    output directories here. Reports, per shared case_id, the corner-error
    delta (B - A): negative means B is better. ``net_effect`` is judged from
    the median delta, not the mean -- a single numerically divergent
    homography fit can swing the mean by billions of pixels and would
    otherwise decide the verdict on its own.
    """
    rows_a = load_records(source_a) if isinstance(source_a, (str, Path)) else list(source_a)
    rows_b = load_records(source_b) if isinstance(source_b, (str, Path)) else list(source_b)
    by_a = {row["case_id"]: row for row in rows_a}
    by_b = {row["case_id"]: row for row in rows_b}
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        raise ValueError("the two runs share no case_id -- nothing to pair")
    deltas, per_case = [], []
    for case_id in shared:
        error_a = float(_nested(by_a[case_id], "final_evaluation", "mean_corner_error_px", default=np.inf))
        error_b = float(_nested(by_b[case_id], "final_evaluation", "mean_corner_error_px", default=np.inf))
        delta = error_b - error_a
        deltas.append(delta)
        per_case.append({
            "case_id": case_id, f"error_{label_a}_px": error_a, f"error_{label_b}_px": error_b,
            "delta_px": delta,
            f"branch_{label_a}": _nested(by_a[case_id], "adaptive_trace", "branch"),
            f"branch_{label_b}": _nested(by_b[case_id], "adaptive_trace", "branch"),
        })
    deltas = np.asarray(deltas)
    finite = deltas[np.isfinite(deltas)]
    return {
        "label_a": label_a, "label_b": label_b, "shared_cases": len(shared),
        "cases_only_in_a": sorted(set(by_a) - set(by_b)),
        "cases_only_in_b": sorted(set(by_b) - set(by_a)),
        "mean_delta_px": float(finite.mean()) if len(finite) else None,
        "median_delta_px": float(np.median(finite)) if len(finite) else None,
        "b_better_count": int(np.sum(deltas < 0)),
        "a_better_count": int(np.sum(deltas > 0)),
        "tied_count": int(np.sum(deltas == 0)),
        "net_effect": (
            "no comparable cases" if not len(finite)
            else f"{label_b} net positive (lower error)" if np.median(finite) < 0
            else f"{label_b} net negative (higher error)" if np.median(finite) > 0
            else "no net effect"
        ),
        "per_case": sorted(per_case, key=lambda row: row["delta_px"], reverse=True),
    }


PARAMETER_NAMES = (
    "translation_x_px", "translation_y_px", "rotation_deg",
    "scale_x", "scale_y", "shear", "perspective_h31", "perspective_h32",
)

# tool_only fits a SIMILARITY transform only (SimilarityHomographyEstimator:
# rotation + uniform scale + translation via cv2.estimateAffinePartial2D) --
# no shear or perspective DOF exists in that branch's own search space, so a
# PSO refinement scoped to it only needs these four.
SIMILARITY_PARAMETER_NAMES = ("translation_x_px", "translation_y_px", "rotation_deg", "scale_x")


def decompose_homography_delta(predicted_homography, reference_homography) -> dict | None:
    """The correction homography ``R = H_gt @ inv(H_pred)``, decomposed into
    named parameters -- exactly what a PSO refinement perturbing the current
    prediction (in CF-pixel output space) would need to search over.

    ``R`` maps a point already transformed by the prediction to where it
    should have landed under ground truth. Its linear 2x2 block is factored
    the same way ``SimilarityHomographyEstimator`` reads out rotation/scale
    from a similarity matrix (``scale=hypot(h00,h10)``,
    ``rotation=atan2(h10,h00)``), generalized with a closed-form shear term
    so it also covers non-similarity (full 8-DOF) residuals. Returns None if
    the predicted homography is singular (no residual is defined).
    """
    predicted = np.asarray(predicted_homography, dtype=np.float64)
    reference = np.asarray(reference_homography, dtype=np.float64)
    if predicted.shape != (3, 3) or reference.shape != (3, 3):
        raise ValueError("homographies must be 3x3")
    if not np.isfinite(predicted).all() or abs(np.linalg.det(predicted)) < 1e-12:
        return None
    residual = reference @ np.linalg.inv(predicted)
    if not np.isfinite(residual).all() or residual[2, 2] == 0:
        return None
    residual = residual / residual[2, 2]
    a, b = residual[0, 0], residual[0, 1]
    c, d = residual[1, 0], residual[1, 1]
    scale_x = float(np.hypot(a, c))
    if scale_x == 0:
        return None
    rotation = float(np.arctan2(c, a))
    cos_t, sin_t = np.cos(rotation), np.sin(rotation)
    # Remove rotation from the second column: [shear, scale_y] = R(-rotation) @ [b, d].
    shear_raw = cos_t * b + sin_t * d
    scale_y = float(-sin_t * b + cos_t * d)
    return {
        "translation_x_px": float(residual[0, 2]), "translation_y_px": float(residual[1, 2]),
        "rotation_deg": float(np.degrees(rotation)),
        "scale_x": scale_x, "scale_y": scale_y,
        "shear": float(shear_raw / scale_x),
        "perspective_h31": float(residual[2, 0]), "perspective_h32": float(residual[2, 1]),
    }


class PSORangeAnalyzer:
    """How far the predicted homography is from ground truth, per transform
    parameter -- i.e. the search radius a PSO refinement perturbing the
    current prediction would need for each of its own parameters.

    A homography fit that numerically diverges (e.g. a near-singular 8-DOF
    fit from too few/too clustered correspondences) can produce a residual
    with absurd scale/translation -- a real failure, but not one a local PSO
    search around the current estimate should try to cover; it needs a
    different registration strategy, not a wider window.
    ``max_realistic_translation_px`` and ``max_realistic_scale_ratio`` gate
    those out of the percentile/range statistics; they're reported
    separately via ``degenerate_count`` so they aren't silently dropped.
    """

    def __init__(
        self, source: str | Path | Iterable[dict], *,
        max_realistic_translation_px: float = 2000.0,
        max_realistic_scale_ratio: float = 20.0,
    ) -> None:
        self.records = load_records(source) if isinstance(source, (str, Path)) else list(source)
        if not self.records:
            raise ValueError("benchmark run contains no records")
        self.max_realistic_translation_px = float(max_realistic_translation_px)
        self.max_realistic_scale_ratio = float(max_realistic_scale_ratio)

    def _is_realistic(self, params: dict) -> bool:
        translation = np.hypot(params["translation_x_px"], params["translation_y_px"])
        scale_ratio = max(
            params["scale_x"], params["scale_y"],
            1 / params["scale_x"] if params["scale_x"] else np.inf,
            1 / params["scale_y"] if params["scale_y"] else np.inf,
        )
        return translation <= self.max_realistic_translation_px and scale_ratio <= self.max_realistic_scale_ratio

    def _parameters(self, rows: list[dict], *, filter_degenerate: bool = True) -> list[dict]:
        """One decomposed-parameter dict per case with a usable residual."""
        output = []
        for row in rows:
            predicted = row.get("final_homography", row.get("homography"))
            reference = row.get("reference_homography")
            if predicted is None or reference is None:
                continue
            params = decompose_homography_delta(predicted, reference)
            if params is None:
                continue
            if filter_degenerate and not self._is_realistic(params):
                continue
            output.append(params)
        return output

    def tool_only_unrefined_rows(self, recipe: str | None = None) -> list[dict]:
        """Cases resolved by the tool_only branch with NO follow-up Dice refinement.

        This is exactly the branch/config a similarity-space PSO refinement
        would sit downstream of: a bare ``SimilarityHomographyEstimator`` fit
        (rotation + uniform scale + translation, 4 DOF, no shear/perspective)
        with nothing correcting it afterwards -- so its residual-to-GT is the
        raw error such a refiner would need to close.
        """
        rows = self._rows(recipe)
        return [
            row for row in rows
            if _nested(row, "adaptive_trace", "branch") == "tool_only"
            and not bool(_nested(row, "pipeline_diagnostics", "tool_only_matching_then_bilateral_refinement", default=False))
        ]

    def degenerate_count(
        self, recipe: str | None = None, *, error_threshold_px: float = 20.0, rows: list[dict] | None = None,
    ) -> dict:
        """How many failing cases were excluded as numerically divergent or singular."""
        rows = self._rows(recipe) if rows is None else rows
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        raw = self._parameters(failing, filter_degenerate=False)
        kept = self._parameters(failing, filter_degenerate=True)
        singular = sum(
            decompose_homography_delta(
                row.get("final_homography", row.get("homography")), row.get("reference_homography"),
            ) is None
            for row in failing
            if row.get("final_homography", row.get("homography")) is not None and row.get("reference_homography") is not None
        )
        return {
            "cases": len(failing), "usable_residuals": len(raw),
            "excluded_singular": singular, "excluded_unrealistic": len(raw) - len(kept),
            "max_realistic_translation_px": self.max_realistic_translation_px,
            "max_realistic_scale_ratio": self.max_realistic_scale_ratio,
        }

    def parameter_table(
        self, recipe: str | None = None, *, error_threshold_px: float = 20.0,
        rows: list[dict] | None = None, parameters: tuple[str, ...] = PARAMETER_NAMES,
    ) -> list[dict]:
        """Percentile range of each residual parameter, for all cases and for currently-failing cases.

        Signed parameters (translation, rotation, shear, perspective) report
        the percentile of the ABSOLUTE value, since a PSO bound is symmetric
        (``±value``); ``scale_x``/``scale_y`` report the percentile of the
        ratio's distance from 1 in the same spirit (``1/value`` if <1).

        Pass ``rows`` (e.g. from ``tool_only_unrefined_rows``) to restrict
        the case set, and ``parameters`` (e.g. ``SIMILARITY_PARAMETER_NAMES``)
        to restrict which residual parameters are reported.
        """
        rows = self._rows(recipe) if rows is None else rows
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        output = []
        for label, members in (("all_cases", rows), (f"over_{error_threshold_px:g}px", failing)):
            case_parameters = self._parameters(members)
            if not case_parameters:
                continue
            for name in parameters:
                values = np.asarray([row[name] for row in case_parameters], dtype=float)
                if name in ("scale_x", "scale_y"):
                    magnitude = np.where(values >= 1, values, 1 / values) - 1
                else:
                    magnitude = np.abs(values)
                output.append({
                    "subset": label, "parameter": name, "cases": len(case_parameters),
                    "p50": float(np.percentile(magnitude, 50)),
                    "p90": float(np.percentile(magnitude, 90)),
                    "p95": float(np.percentile(magnitude, 95)),
                    "max": float(magnitude.max()),
                })
        return output

    def suggested_pso_bounds(
        self, recipe: str | None = None, *, error_threshold_px: float = 20.0,
        percentile: float = 95.0, margin: float = 1.2,
        rows: list[dict] | None = None, parameters: tuple[str, ...] = PARAMETER_NAMES,
    ) -> dict:
        """A concrete symmetric ``±bound`` per parameter covering ``percentile`` of
        currently-failing cases, with a safety margin -- ready to hand to a PSO
        search space (scale bounds are a ratio to multiply/divide the current estimate by).

        Pass ``rows`` (e.g. from ``tool_only_unrefined_rows``) to restrict the
        case set, and ``parameters`` to restrict which bounds are computed.
        """
        rows = self._rows(recipe) if rows is None else rows
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        case_parameters = self._parameters(failing)
        if not case_parameters:
            return {"cases": 0, "bounds": {}}
        bounds = {}
        for name in parameters:
            values = np.asarray([row[name] for row in case_parameters], dtype=float)
            if name in ("scale_x", "scale_y"):
                magnitude = np.where(values >= 1, values, 1 / values) - 1
                bounds[name] = {"scale_ratio_range": [
                    1 / (1 + float(np.percentile(magnitude, percentile)) * margin),
                    1 + float(np.percentile(magnitude, percentile)) * margin,
                ]}
            else:
                bounds[name] = {"±": float(np.percentile(np.abs(values), percentile) * margin)}
        return {"cases": len(case_parameters), "percentile": percentile, "margin": margin, "bounds": bounds}

    def branch_table(self, recipe: str | None = None, *, error_threshold_px: float = 20.0) -> list[dict]:
        """Translation magnitude and rotation percentile, broken out per adaptive branch (failing cases only)."""
        rows = self._rows(recipe)
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        groups: dict[str, list[dict]] = {}
        for row in failing:
            branch = _nested(row, "adaptive_trace", "branch", default="unrecorded")
            groups.setdefault(str(branch or "unrecorded"), []).append(row)
        output = []
        for branch, members in sorted(groups.items()):
            parameters = self._parameters(members)
            if not parameters:
                continue
            translation = np.asarray([np.hypot(row["translation_x_px"], row["translation_y_px"]) for row in parameters])
            rotation = np.abs(np.asarray([row["rotation_deg"] for row in parameters]))
            output.append({
                "branch": branch, "cases": len(parameters),
                "translation_p50_px": float(np.percentile(translation, 50)),
                "translation_p95_px": float(np.percentile(translation, 95)),
                "rotation_p50_deg": float(np.percentile(rotation, 50)),
                "rotation_p95_deg": float(np.percentile(rotation, 95)),
            })
        return output

    def plot_parameter_distributions(
        self, recipe: str | None = None, *, error_threshold_px: float = 20.0, figsize=(15, 8),
        rows: list[dict] | None = None, parameters: tuple[str, ...] = PARAMETER_NAMES,
    ):
        rows = self._rows(recipe) if rows is None else rows
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        case_parameters = self._parameters(failing)
        columns = min(4, len(parameters))
        rows_of_axes = -(-len(parameters) // columns)
        figure, axes = plt.subplots(rows_of_axes, columns, figsize=figsize, squeeze=False)
        for axis, name in zip(axes.flat, parameters):
            values = np.asarray([row[name] for row in case_parameters]) if case_parameters else np.empty(0)
            if len(values):
                axis.hist(values, bins=20, edgecolor="white")
                axis.axvline(0 if name not in ("scale_x", "scale_y") else 1, color="red", linestyle="--", alpha=.5)
            axis.set(title=name)
            axis.grid(alpha=.2)
        for axis in axes.flat[len(parameters):]:
            axis.set_visible(False)
        figure.suptitle(f"Residual homography parameters, cases >{error_threshold_px:g}px (predicted -> GT)")
        figure.tight_layout(); return figure

    def plot_translation_scatter(
        self, recipe: str | None = None, *, error_threshold_px: float = 20.0, figsize=(7, 7),
        rows: list[dict] | None = None,
    ):
        rows = self._rows(recipe) if rows is None else rows
        failing = [row for row in rows if self._error(row) > error_threshold_px]
        parameters = self._parameters(failing)
        figure, axis = plt.subplots(figsize=figsize)
        if parameters:
            axis.scatter(
                [row["translation_x_px"] for row in parameters],
                [row["translation_y_px"] for row in parameters], alpha=.4, s=12,
            )
        axis.axhline(0, color="black", linewidth=.5); axis.axvline(0, color="black", linewidth=.5)
        axis.set(
            title=f"Residual translation, cases >{error_threshold_px:g}px (predicted -> GT correction)",
            xlabel="translation_x [px]", ylabel="translation_y [px]", aspect="equal",
        )
        axis.grid(alpha=.2)
        figure.tight_layout(); return figure

    @staticmethod
    def _error(row: dict) -> float:
        return float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))

    def _rows(self, recipe):
        rows = self.records if recipe is None else [row for row in self.records if row["recipe"] == recipe]
        if not rows:
            raise KeyError(f"no records for recipe {recipe!r}")
        return rows
