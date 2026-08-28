"""Visual diagnostics for correspondence reprojection errors."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from numpy.typing import NDArray

from fido_pipeline.matching import MatchResult


class ReprojectionThresholdVisualizer:
    """Show which matches would pass a pixel reprojection threshold."""

    def __init__(
        self,
        fixed_image: NDArray[np.generic],
        moving_image: NDArray[np.generic],
        matches: MatchResult,
        homography: NDArray[np.floating],
    ) -> None:
        self.fixed_image = np.asarray(fixed_image)
        self.moving_image = np.asarray(moving_image)
        self.matches = matches
        self.homography = np.asarray(homography, dtype=np.float64)

    def errors(self) -> NDArray[np.float64]:
        moving = np.asarray(self.matches.points_moving, dtype=np.float32)
        fixed = np.asarray(self.matches.points_fixed, dtype=np.float64)
        projected = cv2.perspectiveTransform(moving[None], self.homography)[0]
        return np.linalg.norm(projected - fixed, axis=1)

    def show(
        self,
        *,
        threshold_px: float = 5.0,
        count: int | None = 300,
        prioritize_failures: bool = True,
        point_size: float = 18,
        show_lines: bool = True,
        line_width: float = 0.7,
        passing_color: str = "#00C853",
        failing_color: str = "#FF1744",
        bins: int = 60,
        figure_size: tuple[float, float] = (16, 9),
        save_path: str | Path | None = None,
        display: bool = True,
    ) -> Figure:
        if threshold_px < 0 or not np.isfinite(threshold_px):
            raise ValueError("threshold_px must be a finite non-negative number")
        errors = self.errors()
        valid = np.isfinite(errors)
        passing = valid & (errors <= threshold_px)
        failing = valid & ~passing

        candidates = np.flatnonzero(valid)
        if prioritize_failures:
            candidates = candidates[np.argsort(-errors[candidates], kind="stable")]
        if count is not None:
            if count <= 0:
                raise ValueError("count must be positive or None")
            candidates = candidates[:count]

        figure = plt.figure(figsize=figure_size)
        grid = figure.add_gridspec(2, 2, height_ratios=(1, 3))
        histogram = figure.add_subplot(grid[0, :])
        fixed_axis = figure.add_subplot(grid[1, 0])
        moving_axis = figure.add_subplot(grid[1, 1])

        maximum = max(float(errors[valid].max(initial=threshold_px)), threshold_px, 1.0)
        histogram.hist(errors[passing], bins=bins, range=(0, maximum), color=passing_color,
                       alpha=0.75, label=f"Pass ≤ {threshold_px:g}px ({passing.sum()})")
        histogram.hist(errors[failing], bins=bins, range=(0, maximum), color=failing_color,
                       alpha=0.75, label=f"Fail > {threshold_px:g}px ({failing.sum()})")
        histogram.axvline(threshold_px, color="black", linestyle="--", linewidth=2)
        histogram.set(xlabel="Reprojection error [microscope pixels]", ylabel="Match count",
                      title=(f"Mean {errors[valid].mean():.2f}px · median "
                             f"{np.median(errors[valid]):.2f}px · max {errors[valid].max():.2f}px"))
        histogram.legend()

        fixed_axis.imshow(self.fixed_image, cmap="gray" if self.fixed_image.ndim == 2 else None)
        moving_axis.imshow(self.moving_image, cmap="gray" if self.moving_image.ndim == 2 else None)
        fixed_axis.set_title("Microscope correspondences")
        moving_axis.set_title("En-face correspondences")
        colors = np.where(passing[candidates], passing_color, failing_color)
        fixed_points = self.matches.points_fixed[candidates]
        moving_points = self.matches.points_moving[candidates]
        fixed_axis.scatter(fixed_points[:, 0], fixed_points[:, 1], c=colors, s=point_size)
        moving_axis.scatter(moving_points[:, 0], moving_points[:, 1], c=colors, s=point_size)
        if show_lines:
            for fixed, moving, color in zip(fixed_points, moving_points, colors, strict=True):
                figure.add_artist(ConnectionPatch(
                    xyA=fixed, xyB=moving, coordsA=fixed_axis.transData,
                    coordsB=moving_axis.transData, color=color,
                    linewidth=line_width, alpha=0.65,
                ))
        for axis in (fixed_axis, moving_axis):
            axis.set_axis_off()
        figure.tight_layout()
        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=180, bbox_inches="tight")
        if display:
            plt.show()
        return figure
