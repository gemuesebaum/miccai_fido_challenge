"""Metadata-only comparison of independent OCT segmentation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .oct_run_analysis import OCTTrainingRunAnalyzer


class OCTTrainingRunComparator:
    """Compare OCT runs without loading volumes or executing the models."""

    def __init__(self, runs: Mapping[str, str | Path] | Sequence[str | Path]) -> None:
        if isinstance(runs, Mapping):
            items = runs.items()
        else:
            if isinstance(runs, (str, Path)):
                raise TypeError("runs must be a mapping or sequence of run directories")
            items = ((Path(path).resolve().name, path) for path in runs)
        resolved = [(str(name), Path(path)) for name, path in items]
        names = [name for name, _ in resolved]
        if len(names) != len(set(names)):
            raise ValueError("run labels must be unique; use a dictionary for explicit names")
        self.analyzers = {
            name: OCTTrainingRunAnalyzer(path) for name, path in resolved
        }
        if not self.analyzers:
            raise ValueError("at least one OCT run is required")

    def summary_rows(self) -> list[dict]:
        rows = []
        for name, analyzer in self.analyzers.items():
            summary = analyzer.summary()
            metrics = {} if analyzer.test is None else analyzer.test.get("metrics", {})
            best_epoch, best_score = self._best_epoch(analyzer.history)
            row = {
                "run": name, "model": summary.get("model"),
                "model_variant": analyzer.metadata.get("enface_model_variant", "standard"),
                "augmentation_shape": analyzer.metadata.get("augmentation_shape"),
                "epochs": summary.get("epochs"), "best_epoch": best_epoch,
                "best_history_score": best_score,
                "best_validation_score": summary.get("best_selection_score"),
                "mean_dice": metrics.get("mean_dice"),
                "hard_mean_dice": metrics.get("hard_mean_dice"),
                "selection_score": metrics.get("selection_score"),
                "runtime_seconds": metrics.get("runtime_seconds"),
            }
            row.update({
                f"soft_dice/{key}": value
                for key, value in metrics.get("dice_by_class", {}).items()
            })
            row.update({
                f"hard_dice/{key}": value
                for key, value in metrics.get("hard_dice_by_class", {}).items()
            })
            rows.append(row)
        return rows

    @staticmethod
    def _best_epoch(history):
        candidates = []
        for row in history:
            scores = [
                metrics.get("selection_score")
                for metrics in (row.get("validation", {}), row.get("validation_ema", {}))
                if metrics.get("selection_score") is not None
            ]
            if scores:
                candidates.append((int(row["epoch"]), float(max(scores))))
        return max(candidates, key=lambda item: item[1]) if candidates else (None, None)

    def plot_final_performance(self, *, figsize=(13, 6)):
        rows = self.summary_rows()
        metrics = ("mean_dice", "hard_mean_dice", "selection_score")
        x = np.arange(len(rows)); width = .8 / len(metrics)
        figure, axis = plt.subplots(figsize=figsize)
        for index, metric in enumerate(metrics):
            values = [row.get(metric, np.nan) for row in rows]
            bars = axis.bar(
                x + (index - 1) * width, values, width, label=metric,
            )
            axis.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        axis.set_xticks(x, [row["run"] for row in rows], rotation=25, ha="right")
        axis.set(title="Stored OCT test performance", ylabel="Score", ylim=(0, 1))
        axis.legend(); axis.grid(axis="y", alpha=.2); figure.tight_layout()
        return figure

    def plot_per_class_dice(self, *, hard=True, figsize=(15, 6)):
        rows = self.summary_rows(); prefix = "hard_dice/" if hard else "soft_dice/"
        classes = sorted({
            key.removeprefix(prefix) for row in rows for key in row
            if key.startswith(prefix)
        })
        x = np.arange(len(classes)); width = .82 / len(rows)
        figure, axis = plt.subplots(figsize=figsize)
        for index, row in enumerate(rows):
            axis.bar(
                x + (index - (len(rows) - 1) / 2) * width,
                [row.get(prefix + name, np.nan) for name in classes],
                width, label=row["run"],
            )
        axis.set_xticks(x, classes, rotation=25, ha="right")
        axis.set(
            title=f"OCT test {'hard' if hard else 'soft'} Dice by class",
            ylabel="Dice", ylim=(0, 1),
        )
        axis.legend(fontsize=8); axis.grid(axis="y", alpha=.2); figure.tight_layout()
        return figure

    def plot_projection_robustness(self, *, metric="mean_dice", figsize=(13, 6)):
        modes = sorted({
            mode for analyzer in self.analyzers.values()
            for mode in ({} if analyzer.test is None else analyzer.test.get("projection_modes", {}))
        })
        if not modes:
            raise ValueError("runs contain no stored projection-mode evaluation")
        x = np.arange(len(modes)); width = .82 / len(self.analyzers)
        figure, axis = plt.subplots(figsize=figsize)
        for index, (name, analyzer) in enumerate(self.analyzers.items()):
            projection = analyzer.test.get("projection_modes", {})
            axis.bar(
                x + (index - (len(self.analyzers) - 1) / 2) * width,
                [projection.get(mode, {}).get(metric, np.nan) for mode in modes],
                width, label=name,
            )
        axis.set_xticks(x, modes, rotation=20, ha="right")
        axis.set(title=f"OCT input-channel robustness · {metric}", ylabel=metric, ylim=(0, 1))
        axis.legend(fontsize=8); axis.grid(axis="y", alpha=.2); figure.tight_layout()
        return figure

    def plot_learning_curves(self, *, metric="selection_score", figsize=(13, 6)):
        figure, axis = plt.subplots(figsize=figsize)
        for name, analyzer in self.analyzers.items():
            epochs, values = [], []
            for row in analyzer.history:
                candidates = [
                    item.get(metric) for item in (
                        row.get("validation", {}), row.get("validation_ema", {}),
                    ) if item.get(metric) is not None
                ]
                if candidates:
                    epochs.append(row["epoch"]); values.append(max(candidates))
            axis.plot(epochs, values, label=name)
        axis.set(title=f"Best standard/EMA validation {metric}", xlabel="Epoch", ylabel=metric)
        if "dice" in metric or "score" in metric:
            axis.set_ylim(0, 1)
        axis.legend(fontsize=8); axis.grid(alpha=.2); figure.tight_layout()
        return figure

    def plot_best_epochs(self, *, figsize=(12, 5)):
        rows = [row for row in self.summary_rows() if row["best_epoch"] is not None]
        epochs = np.asarray([row["best_epoch"] for row in rows], dtype=float)
        if not len(epochs):
            raise ValueError("runs contain no validation histories")
        median = float(np.median(epochs))
        figure, axis = plt.subplots(figsize=figsize)
        bars = axis.bar(np.arange(len(rows)), epochs)
        axis.bar_label(bars, labels=[str(int(value)) for value in epochs], padding=3)
        axis.axhline(median, color="red", linestyle="--", label=f"median = {median:g}")
        axis.set_xticks(np.arange(len(rows)), [row["run"] for row in rows], rotation=25, ha="right")
        axis.set(title="Best OCT checkpoint epoch", ylabel="Epoch")
        axis.legend(); axis.grid(axis="y", alpha=.2); figure.tight_layout()
        return figure

    def plot_runtime(self, *, figsize=(12, 5)):
        rows = self.summary_rows()
        figure, axis = plt.subplots(figsize=figsize)
        bars = axis.bar(
            [row["run"] for row in rows],
            [row.get("runtime_seconds", np.nan) for row in rows],
        )
        axis.bar_label(bars, fmt="%.2f", padding=3)
        axis.set(title="Stored OCT test runtime", ylabel="Seconds")
        axis.tick_params(axis="x", rotation=25); axis.grid(axis="y", alpha=.2)
        figure.tight_layout(); return figure

    def analyze(self, *, show=True) -> dict:
        report = {
            "summary": self.summary_rows(),
            "final_performance": self.plot_final_performance(),
            "per_class": self.plot_per_class_dice(),
            "projection_robustness": self.plot_projection_robustness(),
            "learning_curves": self.plot_learning_curves(),
            "best_epochs": self.plot_best_epochs(),
            "runtime": self.plot_runtime(),
        }
        if show:
            from IPython.display import display
            display(report["summary"])
            for key in (
                "final_performance", "per_class", "projection_robustness",
                "learning_curves", "best_epochs", "runtime",
            ):
                display(report[key])
        return report
