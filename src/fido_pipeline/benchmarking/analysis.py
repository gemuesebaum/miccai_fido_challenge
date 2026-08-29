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
