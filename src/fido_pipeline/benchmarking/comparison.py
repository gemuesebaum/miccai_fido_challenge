"""Paired comparison across benchmark runs or recipes."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np

from .analysis import BenchmarkRunAnalyzer, _nested


class BenchmarkRunComparator:
    """Align runs by case ID and compare accuracy and speed pairwise."""

    def __init__(self, runs: Mapping[str, str | Path | BenchmarkRunAnalyzer]) -> None:
        if len(runs) < 2:
            raise ValueError("at least two named runs are required")
        self.runs = {
            name: value if isinstance(value, BenchmarkRunAnalyzer) else BenchmarkRunAnalyzer(value)
            for name, value in runs.items()
        }

    def summary_table(self, *, recipe_by_run: Mapping[str, str]) -> list[dict]:
        return [
            {"run": name, **analyzer.summary(recipe_by_run[name])}
            for name, analyzer in self.runs.items()
        ]

    def paired_comparison(
        self,
        first: str,
        second: str,
        *,
        first_recipe: str,
        second_recipe: str,
        tie_tolerance_px: float = 1e-6,
        bootstrap_samples: int = 2_000,
        seed: int = 0,
    ) -> dict:
        first_rows = self._index(first, first_recipe)
        second_rows = self._index(second, second_recipe)
        common = sorted(first_rows.keys() & second_rows.keys())
        if not common:
            raise ValueError("runs have no common case IDs")
        first_error = np.asarray([self._error(first_rows[key]) for key in common])
        second_error = np.asarray([self._error(second_rows[key]) for key in common])
        delta = second_error - first_error
        first_auc = np.asarray([self._auc(first_rows[key]) for key in common])
        second_auc = np.asarray([self._auc(second_rows[key]) for key in common])
        auc_delta = second_auc - first_auc
        clipped_delta = np.clip(second_error, 0, 20) - np.clip(first_error, 0, 20)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(delta), size=(bootstrap_samples, len(delta)))
        auc_bootstrap = auc_delta[indices].mean(axis=1)
        clipped_bootstrap = clipped_delta[indices].mean(axis=1)
        return {
            "first": first,
            "second": second,
            "first_recipe": first_recipe,
            "second_recipe": second_recipe,
            "paired_cases": len(common),
            "first_wins": int(np.sum(delta > tie_tolerance_px)),
            "ties": int(np.sum(np.abs(delta) <= tie_tolerance_px)),
            "second_wins": int(np.sum(delta < -tie_tolerance_px)),
            "mean_error_difference_second_minus_first_px": float(delta.mean()),
            "median_error_difference_second_minus_first_px": float(np.median(delta)),
            "mean_clipped_error_difference_second_minus_first_px": float(clipped_delta.mean()),
            "clipped_error_bootstrap_95_ci_px": [
                float(value) for value in np.percentile(clipped_bootstrap, [2.5, 97.5])
            ],
            "mean_auc_difference_second_minus_first": float(auc_delta.mean()),
            "auc_difference_bootstrap_95_ci": [
                float(value) for value in np.percentile(auc_bootstrap, [2.5, 97.5])
            ],
            "first_pass_rate_20px": float(np.mean(first_error <= 20)),
            "second_pass_rate_20px": float(np.mean(second_error <= 20)),
            "case_ids": common,
        }

    def plot_paired_errors(
        self,
        first: str,
        second: str,
        *,
        first_recipe: str,
        second_recipe: str,
        maximum_display_error_px: float | None = 50.0,
        display: bool = True,
    ):
        first_rows, second_rows = self._index(first, first_recipe), self._index(second, second_recipe)
        common = sorted(first_rows.keys() & second_rows.keys())
        x = np.asarray([self._error(first_rows[key]) for key in common])
        y = np.asarray([self._error(second_rows[key]) for key in common])
        if maximum_display_error_px is not None:
            limit = float(maximum_display_error_px)
            plotted_x, plotted_y = np.clip(x, 0, limit), np.clip(y, 0, limit)
            maximum = limit
        else:
            plotted_x, plotted_y = x, y
            maximum = max(x.max(initial=1), y.max(initial=1))
        figure, axis = plt.subplots(figsize=(7, 7))
        axis.scatter(plotted_x, plotted_y, alpha=.7)
        axis.plot([0, maximum], [0, maximum], "k--", alpha=.5)
        axis.axvline(20, color="red", linestyle=":", alpha=.5)
        axis.axhline(20, color="red", linestyle=":", alpha=.5)
        axis.set(
            xlabel=f"{first} / {first_recipe} error [px]",
            ylabel=f"{second} / {second_recipe} error [px]",
            title=(
                f"Paired comparison · {len(common)} cases"
                + (f" · display clipped at {maximum:g}px" if maximum_display_error_px is not None else "")
            ),
        )
        axis.grid(alpha=.2); figure.tight_layout()
        if display:
            plt.show()
        return figure

    def _index(self, run, recipe):
        return {
            row["case_id"]: row for row in self.runs[run].records
            if row["recipe"] == recipe
        }

    @staticmethod
    def _error(row):
        return float(_nested(row, "final_evaluation", "mean_corner_error_px", default=np.inf))

    @staticmethod
    def _auc(row):
        return float(_nested(row, "final_evaluation", "fido_auc", default=0.0))
