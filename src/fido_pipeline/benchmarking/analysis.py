"""Read-only analysis of one benchmark run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def load_records(source: str | Path) -> list[dict]:
    path = Path(source)
    if path.is_dir():
        path = path / "cases.jsonl"
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _nested(record: dict, *keys, default=None):
    value = record
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


class BenchmarkRunAnalyzer:
    """Aggregate accuracy, reliability, confidence, Dice, and timing for one run."""

    def __init__(self, source: str | Path | Iterable[dict]) -> None:
        self.source = source
        self.records = load_records(source) if isinstance(source, (str, Path)) else list(source)
        if not self.records:
            raise ValueError("benchmark run contains no records")

    @property
    def recipes(self) -> tuple[str, ...]:
        return tuple(sorted({str(row["recipe"]) for row in self.records}))

    def summary(self, recipe: str | None = None) -> dict:
        rows = self._rows(recipe)
        errors = self._finite(rows, "final_evaluation", "mean_corner_error_px")
        initial_errors = self._finite(rows, "initial_evaluation", "mean_corner_error_px")
        runtimes = self._finite(rows, "case_wall_runtime_ms")
        pipeline_runtimes = self._finite(rows, "runtime_ms")
        auc = self._finite(rows, "final_evaluation", "fido_auc")
        return {
            "recipe": recipe or "all",
            "cases": len(rows),
            "successful": sum(bool(row.get("success")) for row in rows),
            "failure_rate": float(np.mean([not bool(row.get("success")) for row in rows])),
            "pass_rate_10px": self._pass_rate(rows, 10),
            "pass_rate_20px": self._pass_rate(rows, 20),
            "mean_corner_error_px": self._mean(errors),
            "median_corner_error_px": self._median(errors),
            "p90_corner_error_px": self._percentile(errors, 90),
            "mean_initial_corner_error_px": self._mean(initial_errors),
            "mean_fido_auc": self._mean(auc),
            "mean_case_wall_runtime_ms": self._mean(runtimes),
            "median_case_wall_runtime_ms": self._median(runtimes),
            "p95_case_wall_runtime_ms": self._percentile(runtimes, 95),
            "mean_pipeline_runtime_ms": self._mean(pipeline_runtimes),
            "total_case_wall_runtime_ms": float(np.sum(runtimes)),
            "over_20_seconds": int(np.sum(np.asarray(runtimes) > 20_000)),
            "dice_improved_fraction": self._dice_improved_fraction(rows),
        }

    def summaries(self) -> list[dict]:
        return [self.summary(recipe) for recipe in self.recipes]

    def challenge_summary(
        self, recipe: str | None = None, *, thresholds: Iterable[int] = (5, 10, 15, 20),
    ) -> dict:
        """Metrics in challenge units, counting exceptions as infinite error."""
        rows = self._rows(recipe)
        errors = self._all_errors(rows)
        finite = errors[np.isfinite(errors)]
        result = {
            "recipe": recipe or (self.recipes[0] if len(self.recipes) == 1 else "all"),
            "case_count": len(rows),
            "fido_auc_0_20": float(np.mean([
                np.mean(errors <= threshold) for threshold in range(21)
            ])),
            "mean_error_px_finite_only": float(finite.mean()) if len(finite) else None,
            "median_error_px_finite_only": float(np.median(finite)) if len(finite) else None,
            "p90_error_px_finite_only": float(np.percentile(finite, 90)) if len(finite) else None,
            "pipeline_failure_count": sum(not bool(row.get("pipeline_success", row.get("success"))) for row in rows),
            "pipeline_failure_rate": float(np.mean([
                not bool(row.get("pipeline_success", row.get("success"))) for row in rows
            ])),
            "challenge_failure_count_over_20px": int(np.sum(errors > 20)),
            "challenge_failure_rate_over_20px": float(np.mean(errors > 20)),
        }
        for threshold in thresholds:
            count = int(np.sum(errors <= threshold))
            result[f"within_{int(threshold)}px_count"] = count
            result[f"within_{int(threshold)}px_rate"] = count / len(errors)
        return result

    def analyze(
        self, recipe: str | None = None, *, worst_case_count: int = 20,
        show: bool = True,
    ) -> dict:
        """Produce the standard complete analysis for one benchmark output."""
        resolved = self._resolve_recipe(recipe)
        report = {
            "summary": self.challenge_summary(resolved),
            "threshold_table": self.threshold_table(resolved),
            "scenario_table": self.group_table(resolved, "scenario"),
            "branch_table": self.group_table(resolved, "adaptive_branch"),
            "failure_table": self.failure_table(resolved),
            "worst_cases": self.worst_cases(recipe=resolved, count=worst_case_count),
            "auc_curve": self.plot_auc_curve(resolved),
            "error_distribution": self.plot_error_distribution(resolved),
            "group_performance": self.plot_group_performance(resolved),
            "runtime_and_failures": self.plot_runtime_and_failures(resolved),
        }
        if show:
            from IPython.display import display
            for key in ("summary", "threshold_table", "scenario_table", "branch_table", "failure_table"):
                display(report[key])
            for key in ("auc_curve", "error_distribution", "group_performance", "runtime_and_failures"):
                display(report[key])
            display({"worst_cases": report["worst_cases"]})
        return report

    def threshold_table(
        self, recipe: str | None = None, *, maximum_px: int = 20,
    ) -> list[dict]:
        rows = self._rows(recipe)
        errors = self._all_errors(rows)
        return [{
            "threshold_px": threshold,
            "passing_count": int(np.sum(errors <= threshold)),
            "failing_count": int(np.sum(errors > threshold)),
            "passing_rate": float(np.mean(errors <= threshold)),
        } for threshold in range(maximum_px + 1)]

    def group_table(self, recipe: str | None, group: str) -> list[dict]:
        rows = self._rows(recipe)
        groups: dict[str, list[dict]] = {}
        for row in rows:
            if group == "adaptive_branch":
                value = _nested(row, "adaptive_trace", "branch", default="unrecorded")
            else:
                value = row.get(group, "unrecorded")
            groups.setdefault(str(value or "unrecorded"), []).append(row)
        output = []
        for name, members in sorted(groups.items()):
            errors = self._all_errors(members)
            finite = errors[np.isfinite(errors)]
            output.append({
                group: name, "cases": len(members),
                "auc_0_20": float(np.mean([np.mean(errors <= t) for t in range(21)])),
                "within_10px_rate": float(np.mean(errors <= 10)),
                "within_20px_rate": float(np.mean(errors <= 20)),
                "over_20px_count": int(np.sum(errors > 20)),
                "median_error_px_finite_only": float(np.median(finite)) if len(finite) else None,
            })
        return output

    def failure_table(self, recipe: str | None = None) -> list[dict]:
        output = []
        for row in self._rows(recipe):
            error = float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))
            if error <= 20:
                continue
            output.append({
                "case_id": row.get("case_id"), "scenario": row.get("scenario"),
                "error_px": error, "failure_type": row.get("failure_type"),
                "pipeline_success": bool(row.get("pipeline_success", row.get("success"))),
                "adaptive_branch": _nested(row, "adaptive_trace", "branch"),
                "registration_method": row.get("registration_method", row.get("method")),
                "exception_type": _nested(row, "exception", "type"),
                "exception_message": _nested(row, "exception", "message"),
            })
        return sorted(output, key=lambda row: row["error_px"], reverse=True)

    def plot_auc_curve(self, recipe: str | None = None, *, figsize=(10, 6)):
        table = self.threshold_table(recipe)
        thresholds = [row["threshold_px"] for row in table]
        rates = [row["passing_rate"] for row in table]
        auc = float(np.mean(rates))
        figure, axis = plt.subplots(figsize=figsize)
        axis.step(thresholds, rates, where="post", linewidth=2, label=f"FIDO AUC={auc:.4f}")
        axis.fill_between(thresholds, rates, step="post", alpha=.2)
        axis.scatter((10, 20), (rates[10], rates[20]), zorder=3)
        axis.set(
            title="FIDO success curve (0–20 px)", xlabel="Mean corner-error threshold [px]",
            ylabel="Fraction of cases passing", xlim=(0, 20), ylim=(0, 1),
        )
        axis.set_xticks(range(0, 21, 2)); axis.grid(alpha=.25); axis.legend()
        figure.tight_layout(); return figure

    def plot_error_distribution(self, recipe: str | None = None, *, figsize=(14, 5)):
        errors = self._all_errors(self._rows(recipe))
        finite = errors[np.isfinite(errors)]
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        if len(finite):
            upper = max(20., float(np.percentile(finite, 95)))
            axes[0].hist(np.clip(finite, 0, upper), bins=20, edgecolor="white")
            ordered = np.sort(finite)
            axes[1].step(ordered, np.arange(1, len(ordered) + 1) / len(errors), where="post")
        for axis in axes:
            axis.axvline(10, color="orange", linestyle="--", label="10 px")
            axis.axvline(20, color="red", linestyle="--", label="20 px")
            axis.grid(alpha=.2); axis.legend()
        axes[0].set(title="Finite error histogram (95th percentile clipped)", xlabel="Mean corner error [px]", ylabel="Cases")
        axes[1].set(title="Empirical cumulative success", xlabel="Mean corner error [px]", ylabel="Fraction of all cases", ylim=(0, 1))
        figure.tight_layout(); return figure

    def plot_group_performance(self, recipe: str | None = None, *, figsize=(15, 6)):
        table = self.group_table(recipe, "scenario")
        names = [row["scenario"] for row in table]
        x = np.arange(len(names)); width = .27
        figure, axis = plt.subplots(figsize=figsize)
        axis.bar(x - width, [row["auc_0_20"] for row in table], width, label="AUC 0–20")
        axis.bar(x, [row["within_10px_rate"] for row in table], width, label="≤10 px")
        axis.bar(x + width, [row["within_20px_rate"] for row in table], width, label="≤20 px")
        axis.set(title="Performance by scenario", ylabel="Rate", ylim=(0, 1), xticks=x, xticklabels=names)
        axis.tick_params(axis="x", rotation=35); axis.grid(axis="y", alpha=.2); axis.legend()
        figure.tight_layout(); return figure

    def plot_runtime_and_failures(self, recipe: str | None = None, *, figsize=(14, 5)):
        rows = self._rows(recipe)
        runtimes = np.asarray([
            float(row.get("case_wall_runtime_ms")) / 1000
            for row in rows if row.get("case_wall_runtime_ms") is not None
        ])
        kinds: dict[str, int] = {}
        for row in rows:
            error = float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))
            kind = "≤20 px" if error <= 20 else str(row.get("failure_type") or ">20 px")
            kinds[kind] = kinds.get(kind, 0) + 1
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        axes[0].hist(runtimes, bins=min(20, max(1, len(runtimes))), edgecolor="white")
        axes[0].set(title="Case runtime", xlabel="Seconds", ylabel="Cases")
        axes[1].bar(tuple(kinds), tuple(kinds.values()))
        axes[1].set(title="Outcome and failure types", ylabel="Cases")
        axes[1].tick_params(axis="x", rotation=30)
        for axis in axes: axis.grid(axis="y", alpha=.2)
        figure.tight_layout(); return figure

    def worst_cases(self, *, recipe: str | None = None, count: int = 20) -> list[dict]:
        rows = self._rows(recipe)
        ranked = sorted(
            rows,
            key=lambda row: float(_nested(
                row, "final_evaluation", "mean_corner_error_px", default=float("-inf")
            )),
            reverse=True,
        )
        return [{
            "case_id": row["case_id"],
            "recipe": row["recipe"],
            "error_px": _nested(row, "final_evaluation", "mean_corner_error_px"),
            "initial_error_px": _nested(row, "initial_evaluation", "mean_corner_error_px"),
            "roma_median": _nested(row, "correspondence_diagnostics", "selected_median_confidence"),
            "dice_after": self._selected_dice(row),
            "runtime_ms": row.get("case_wall_runtime_ms"),
            "final_homography": row.get("final_homography", row.get("homography")),
        } for row in ranked[:count]]

    def failure_detection_table(
        self,
        *,
        recipe: str,
        confidence_thresholds: Iterable[float],
        failure_error_px: float = 20.0,
    ) -> list[dict]:
        rows = self._rows(recipe)
        output = []
        for threshold in confidence_thresholds:
            actual = np.asarray([
                float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))
                > failure_error_px for row in rows
            ])
            predicted = np.asarray([
                float(_nested(row, "correspondence_diagnostics", "selected_median_confidence", default=-np.inf))
                < threshold for row in rows
            ])
            tp = int(np.sum(actual & predicted)); fp = int(np.sum(~actual & predicted))
            fn = int(np.sum(actual & ~predicted)); tn = int(np.sum(~actual & ~predicted))
            output.append({
                "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "sensitivity": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
            })
        return output

    def plot_overview(self, recipe: str, *, display: bool = True):
        rows = self._rows(recipe)
        final = np.asarray(self._finite(rows, "final_evaluation", "mean_corner_error_px"))
        initial = np.asarray(self._finite(rows, "initial_evaluation", "mean_corner_error_px"))
        confidence, errors, dice, runtimes = [], [], [], []
        for row in rows:
            error = _nested(row, "final_evaluation", "mean_corner_error_px")
            median = _nested(row, "correspondence_diagnostics", "selected_median_confidence")
            if error is not None and median is not None:
                confidence.append(median); errors.append(error)
            selected_dice = self._selected_dice(row)
            if error is not None and selected_dice is not None:
                dice.append((selected_dice, error))
            if row.get("case_wall_runtime_ms") is not None:
                runtimes.append(row["case_wall_runtime_ms"] / 1000)
        figure, axes = plt.subplots(2, 2, figsize=(13, 10))
        if len(initial) == len(final):
            axes[0, 0].scatter(initial, final, alpha=.7)
            maximum = max(initial.max(initial=1), final.max(initial=1))
            axes[0, 0].plot([0, maximum], [0, maximum], "k--", alpha=.4)
        axes[0, 0].set(xlabel="Initial error [px]", ylabel="Refined error [px]", title="Dice refinement")
        axes[0, 1].scatter(confidence, errors, alpha=.7)
        axes[0, 1].set(xlabel="RoMa median confidence", ylabel="Final error [px]", title="Confidence versus error")
        if dice:
            axes[1, 0].scatter(*zip(*dice), alpha=.7)
        axes[1, 0].set(xlabel="Final Dice", ylabel="Final error [px]", title="Dice versus error")
        axes[1, 1].hist(runtimes, bins=min(20, max(1, len(runtimes))))
        axes[1, 1].set(xlabel="Case runtime [s]", ylabel="Count", title="Runtime distribution")
        axes[0, 0].axhline(20, color="red", linestyle="--", alpha=.5)
        axes[0, 1].axhline(20, color="red", linestyle="--", alpha=.5)
        axes[1, 0].axhline(20, color="red", linestyle="--", alpha=.5)
        for axis in axes.flat:
            axis.grid(alpha=.2)
        figure.suptitle(recipe); figure.tight_layout()
        if display:
            plt.show()
        return figure

    def write_summary(self, output: str | Path) -> Path:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summaries(), indent=2) + "\n", encoding="utf-8")
        return path

    def _rows(self, recipe):
        rows = self.records if recipe is None else [row for row in self.records if row["recipe"] == recipe]
        if not rows:
            raise KeyError(f"no records for recipe {recipe!r}")
        return rows

    def _resolve_recipe(self, recipe):
        if recipe is not None:
            self._rows(recipe)
            return recipe
        if len(self.recipes) != 1:
            raise ValueError(f"benchmark contains multiple recipes; choose one of {self.recipes}")
        return self.recipes[0]

    @staticmethod
    def _all_errors(rows):
        return np.asarray([
            float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))
            for row in rows
        ], dtype=float)

    @staticmethod
    def _finite(rows, *keys):
        values = [_nested(row, *keys) for row in rows]
        return [float(value) for value in values if value is not None and np.isfinite(value)]

    @staticmethod
    def _mean(values): return float(np.mean(values)) if values else None
    @staticmethod
    def _median(values): return float(np.median(values)) if values else None
    @staticmethod
    def _percentile(values, q): return float(np.percentile(values, q)) if values else None

    @staticmethod
    def _pass_rate(rows, threshold):
        values = []
        for row in rows:
            passes = _nested(row, "final_evaluation", "pass_thresholds", default={})
            value = passes.get(str(threshold), passes.get(threshold))
            if value is not None:
                values.append(bool(value))
        return float(np.mean(values)) if values else None

    @staticmethod
    def _selected_dice(row):
        method = row.get("method")
        for candidate in row.get("candidates", []):
            if candidate.get("method") == method:
                return _nested(candidate, "diagnostics", "mean_dice_after")
        candidates = row.get("candidates", [])
        return _nested(candidates[-1], "diagnostics", "mean_dice_after") if candidates else None

    def _dice_improved_fraction(self, rows):
        changes = []
        for row in rows:
            for candidate in row.get("candidates", []):
                before = _nested(candidate, "diagnostics", "mean_dice_before")
                after = _nested(candidate, "diagnostics", "mean_dice_after")
                if before is not None and after is not None:
                    changes.append(after > before)
                    break
        return float(np.mean(changes)) if changes else None
