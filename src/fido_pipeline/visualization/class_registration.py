"""Plots for semantic class-aware homography comparison."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fido_pipeline.registration import RegistrationResult


class ClassAwareRegistrationVisualizer:
    """Visualize class overlap, optimization history, and method comparison."""

    def __init__(
        self,
        fixed_probability: np.ndarray,
        moving_probability: np.ndarray,
        class_names: Sequence[str],
    ) -> None:
        self.fixed = np.asarray(fixed_probability, dtype=np.float32)
        self.moving = np.asarray(moving_probability, dtype=np.float32)
        self.class_names = tuple(class_names)
        if self.fixed.ndim != 3 or self.moving.ndim != 3:
            raise ValueError("probabilities must have shape (C,H,W)")
        if len(self.class_names) != self.fixed.shape[0] or self.fixed.shape[0] != self.moving.shape[0]:
            raise ValueError("class_names and channel counts must agree")

    def show_comparison(
        self,
        results: Sequence[RegistrationResult],
        *,
        class_indices: Sequence[int] | None = None,
        threshold: float = 0.5,
        figure_size: tuple[float, float] | None = None,
        display: bool = True,
    ) -> Figure:
        """Show fixed masks, warped masks, and overlap for every method/class."""
        indices = tuple(range(len(self.class_names))) if class_indices is None else tuple(class_indices)
        rows, columns = len(indices), 1 + len(results)
        figure, axes = plt.subplots(
            rows, columns,
            figsize=figure_size or (5 * columns, 4 * rows),
            squeeze=False,
        )
        height, width = self.fixed.shape[1:]
        for row, class_index in enumerate(indices):
            fixed = self.fixed[class_index]
            axes[row, 0].imshow(fixed, cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_title(f"Fixed · {self.class_names[class_index]}")
            for column, result in enumerate(results, start=1):
                warped = cv2.warpPerspective(
                    self.moving[class_index], result.homography, (width, height),
                    flags=cv2.INTER_LINEAR,
                )
                overlap = np.zeros((height, width, 3), dtype=np.float32)
                overlap[..., 0] = fixed
                overlap[..., 1] = warped
                dice = self._dice(fixed, warped, threshold)
                axes[row, column].imshow(np.clip(overlap, 0, 1))
                axes[row, column].set_title(
                    f"{result.method} · Dice {dice:.3f}\nred=fixed, green=warped"
                )
            for axis in axes[row]:
                axis.axis("off")
        figure.tight_layout()
        if display:
            plt.show()
        return figure

    @staticmethod
    def show_loss(
        refined: RegistrationResult,
        *,
        figure_size: tuple[float, float] = (8, 4),
        display: bool = True,
    ) -> Figure:
        history = np.asarray(refined.diagnostics.get("loss_history", []), dtype=float)
        if not len(history):
            raise ValueError("result does not contain a loss_history")
        figure, axis = plt.subplots(figsize=figure_size)
        axis.plot(np.arange(1, len(history) + 1), history, color="#7656ff")
        axis.set(xlabel="Iteration", ylabel="Class-aware Dice loss", title="Homography refinement")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        if display:
            plt.show()
        return figure

    @staticmethod
    def _dice(first, second, threshold):
        first = first >= threshold
        second = second >= threshold
        denominator = first.sum() + second.sum()
        return float((2 * np.logical_and(first, second).sum() + 1) / (denominator + 1))
