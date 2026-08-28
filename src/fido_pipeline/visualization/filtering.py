"""Diagnostics for choosing a correspondence confidence threshold."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fido_pipeline.matching import MatchResult


class CorrespondenceFilterVisualizer:
    """Visualize the confidence distribution and retained/rejected matches."""

    def __init__(self, matches: MatchResult) -> None:
        self.matches = matches

    def show(
        self,
        *,
        threshold: float | None,
        bins: int = 50,
        retained_color: str = "#00C853",
        rejected_color: str = "#FF5252",
        figure_size: tuple[float, float] = (11, 4.5),
        log_count: bool = False,
        save_path: str | Path | None = None,
        display: bool = True,
    ) -> Figure:
        confidence = np.asarray(self.matches.confidence, dtype=np.float64).reshape(-1)
        confidence = confidence[np.isfinite(confidence)]
        if bins < 1:
            raise ValueError("bins must be positive")
        if threshold is not None and not np.isfinite(threshold):
            raise ValueError("threshold must be finite or None")
        keep = np.ones(len(confidence), dtype=bool) if threshold is None else confidence >= threshold

        figure, axes = plt.subplots(1, 2, figsize=figure_size)
        if threshold is None:
            axes[0].hist(confidence, bins=bins, color=retained_color, alpha=0.85,
                         label=f"Retained ({len(confidence)})")
        else:
            value_range = (float(confidence.min(initial=0)), float(confidence.max(initial=1)))
            axes[0].hist(confidence[~keep], bins=bins, range=value_range,
                         color=rejected_color, alpha=0.75, label=f"Rejected ({(~keep).sum()})")
            axes[0].hist(confidence[keep], bins=bins, range=value_range,
                         color=retained_color, alpha=0.75, label=f"Retained ({keep.sum()})")
            axes[0].axvline(threshold, color="black", linestyle="--", linewidth=2,
                            label=f"Threshold {threshold:g}")
        axes[0].set(xlabel="RoMaV2 confidence", ylabel="Match count",
                    title="Confidence distribution")
        axes[0].set_yscale("log" if log_count else "linear")
        axes[0].legend()

        sorted_confidence = np.sort(confidence)
        sorted_keep = np.ones(len(sorted_confidence), dtype=bool) if threshold is None else sorted_confidence >= threshold
        colors = np.where(sorted_keep, retained_color, rejected_color)
        axes[1].scatter(sorted_confidence, np.arange(1, len(sorted_confidence) + 1),
                        c=colors, s=12, alpha=0.75)
        if threshold is not None:
            axes[1].axvline(threshold, color="black", linestyle="--", linewidth=2)
        percentage = 100 * keep.mean() if len(keep) else 0
        axes[1].set(xlabel="RoMaV2 confidence", ylabel="Sorted match rank",
                    title=f"Retained {keep.sum()} / {len(keep)} ({percentage:.1f}%)")
        figure.tight_layout()
        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=180, bbox_inches="tight")
        if display:
            plt.show()
        return figure
