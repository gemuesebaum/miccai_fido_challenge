"""Metadata-only comparison of independent fundus segmentation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .run_analysis import FundusTrainingRunAnalyzer


class FundusTrainingRunComparator:
    """Compare any number of run directories without model inference."""

    def __init__(self, runs: Mapping[str, str | Path] | Sequence[str | Path]) -> None:
        if isinstance(runs, Mapping):
            items = runs.items()
        else:
            if isinstance(runs, (str, Path)):
                raise TypeError("runs must be a mapping or a sequence of run directories")
            items = ((Path(path).resolve().name, path) for path in runs)
        resolved = [(str(name), Path(path)) for name, path in items]
        names = [name for name, _ in resolved]
        if len(names) != len(set(names)):
            raise ValueError(
                "run labels must be unique; use a dictionary to name directories "
                "whose final folder names are identical"
            )
        self.analyzers = {
            name: FundusTrainingRunAnalyzer(path) for name, path in resolved
        }
        if not self.analyzers:
            raise ValueError("at least one run directory is required")

    def summary_rows(self) -> list[dict]:
        rows = []
        for name, analyzer in self.analyzers.items():
            summary, metrics = analyzer.summary(), analyzer.final_metrics()
            scored_epochs = []
            for row in analyzer.history:
                scores = [
                    metrics.get("selection_score")
                    for metrics in (
                        row.get("validation", {}), row.get("validation_ema", {}),
                    )
                    if metrics.get("selection_score") is not None
                ]
                if scores:
                    # Training checkpoints whichever of the standard and EMA
                    # weights has the higher selection score at this epoch.
                    scored_epochs.append((int(row["epoch"]), float(max(scores))))
            best_epoch, best_history_score = (
                max(scored_epochs, key=lambda item: item[1])
                if scored_epochs else (None, None)
            )
            rows.append({
                "run": name,
                "model": summary.get("model"),
                "epochs": summary.get("epochs"),
                "best_epoch": best_epoch,
                "best_history_score": best_history_score,
                "best_validation_score": summary.get("best_selection_score"),
                **metrics,
            })
        return rows

    def plot_best_epochs(self, *, figsize=(12, 5)):
        """Plot each run's best validation epoch and their median."""
        rows = self.summary_rows()
        valid = [row for row in rows if row["best_epoch"] is not None]
        if not valid:
            raise ValueError("none of the runs contains validation selection scores")
        epochs = np.asarray([row["best_epoch"] for row in valid], dtype=float)
        median = float(np.median(epochs))
        figure, axis = plt.subplots(figsize=figsize)
        bars = axis.bar(
            np.arange(len(valid)), epochs, color="tab:blue", alpha=.82,
        )
        axis.axhline(
            median, color="tab:red", linestyle="--", linewidth=2,
            label=f"median best epoch = {median:g}",
        )
        axis.bar_label(bars, labels=[str(int(value)) for value in epochs], padding=3)
        axis.set_xticks(
            np.arange(len(valid)), [row["run"] for row in valid],
            rotation=25, ha="right",
        )
        axis.set(
            title="Best checkpoint epoch by run", ylabel="Epoch",
            ylim=(0, max(epochs.max() * 1.15, median + 1)),
        )
        axis.legend(); axis.grid(axis="y", alpha=.2)
        figure.tight_layout()
        return figure

    def plot_final_performance(
        self, *, metrics: Sequence[str] = (
            "mean_dice", "hard_mean_dice", "soft_dice/vessels",
            "hard_dice/vessels", "tool_mean_dice",
        ), figsize=(14, 6),
    ):
        rows = self.summary_rows()
        x = np.arange(len(rows)); width = .82 / max(1, len(metrics))
        figure, axis = plt.subplots(figsize=figsize)
        for index, metric in enumerate(metrics):
            values = [row.get(metric, np.nan) for row in rows]
            axis.bar(x + (index - (len(metrics) - 1) / 2) * width, values, width, label=metric)
        axis.set_xticks(x, [row["run"] for row in rows], rotation=25, ha="right")
        axis.set(title="Stored held-out performance", ylabel="Score", ylim=(0, 1))
        axis.legend(fontsize=8, ncol=2); axis.grid(axis="y", alpha=.2)
        figure.tight_layout()
        return figure

    def plot_per_class_dice(self, *, hard: bool = True, figsize=(15, 6)):
        prefix = "hard_dice/" if hard else "soft_dice/"
        rows = self.summary_rows()
        classes = sorted({key.removeprefix(prefix) for row in rows for key in row if key.startswith(prefix)})
        x = np.arange(len(classes)); width = .82 / len(rows)
        figure, axis = plt.subplots(figsize=figsize)
        for index, row in enumerate(rows):
            values = [row.get(prefix + name, np.nan) for name in classes]
            axis.bar(x + (index - (len(rows) - 1) / 2) * width, values, width, label=row["run"])
        axis.set_xticks(x, classes, rotation=25, ha="right")
        axis.set(title=f"Stored test {'hard' if hard else 'soft'} Dice by class", ylabel="Dice", ylim=(0, 1))
        axis.legend(fontsize=8); axis.grid(axis="y", alpha=.2)
        figure.tight_layout()
        return figure

    def plot_learning_curves(self, *, metric: str = "selection_score", figsize=(13, 6)):
        figure, axis = plt.subplots(figsize=figsize)
        for name, analyzer in self.analyzers.items():
            epochs, values = [], []
            for row in analyzer.history:
                value = row.get("validation", {}).get(metric)
                if value is not None:
                    epochs.append(row["epoch"]); values.append(value)
            axis.plot(epochs, values, label=name)
        axis.set(title=f"Validation {metric}", xlabel="Epoch", ylabel=metric)
        if "dice" in metric or "score" in metric:
            axis.set_ylim(0, 1)
        axis.legend(fontsize=8); axis.grid(alpha=.2)
        figure.tight_layout()
        return figure

    def analyze(self, *, show: bool = True) -> dict:
        report = {
            "summary": self.summary_rows(),
            "final_performance": self.plot_final_performance(),
            "per_class": self.plot_per_class_dice(),
            "learning_curves": self.plot_learning_curves(),
            "best_epochs": self.plot_best_epochs(),
        }
        if show:
            from IPython.display import display
            display(report["summary"])
            for key in ("final_performance", "per_class", "learning_curves", "best_epochs"):
                display(report[key])
        return report
