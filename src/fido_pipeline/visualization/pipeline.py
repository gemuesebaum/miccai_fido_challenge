"""Visualization and geometric diagnostics for registration pipeline output."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from fido_pipeline.pipeline import BinaryMaskRegistrationOutput

WarpView = Literal["average", "rgb", "warped_enface"]


class RegistrationPipelineVisualizer:
    """Inspect an estimated warp and its FIDO ground-truth footprint."""

    NORMALIZED_CORNERS = np.array(
        [[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64
    )

    def __init__(
        self,
        output: BinaryMaskRegistrationOutput,
        microscope_image: NDArray[np.generic],
        *,
        enface_image: NDArray[np.generic] | None = None,
        ground_truth: NDArray[np.floating] | None = None,
    ) -> None:
        self.output = output
        self.microscope_image = np.asarray(microscope_image)
        self.enface_image = np.asarray(
            output.enface.image if enface_image is None else enface_image
        )
        self.ground_truth = None if ground_truth is None else np.asarray(ground_truth, dtype=np.float64)

    def corner_errors(self) -> tuple[NDArray[np.float64], float]:
        """Return four pixel distances and their mean."""
        if self.ground_truth is None:
            raise ValueError("ground_truth is required for corner errors")
        predicted = self._transform(self.output.normalized_homography, self.NORMALIZED_CORNERS)
        expected = self._transform(self.ground_truth, self.NORMALIZED_CORNERS)
        errors = np.linalg.norm(predicted - expected, axis=1)
        return errors, float(errors.mean())

    def show(
        self,
        *,
        view: WarpView = "average",
        alpha: float = 0.5,
        show_footprints: bool = True,
        show_deltas: bool = True,
        annotate_corner_errors: bool = True,
        predicted_color: str = "#FFD43B",
        ground_truth_color: str = "#00E5A8",
        delta_color: str = "#FF5C8A",
        line_width: float = 2.0,
        figure_size: tuple[float, float] = (10, 10),
        title: str | None = None,
        save_path: str | Path | None = None,
        display: bool = True,
    ) -> Figure:
        if view not in ("average", "rgb", "warped_enface"):
            raise ValueError(f"unknown view: {view}")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        rgb = self._rgb_float(self.microscope_image)
        height, width = rgb.shape[:2]
        enface = self._gray_float(self.enface_image)
        warped = cv2.warpPerspective(
            enface,
            self.output.registration.homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
        )
        support = cv2.warpPerspective(
            np.ones(enface.shape, dtype=np.uint8),
            self.output.registration.homography,
            (width, height),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)
        warped_rgb = np.repeat(warped[..., None], 3, axis=2)
        if view == "rgb":
            canvas = rgb
        elif view == "warped_enface":
            canvas = warped_rgb
        else:
            canvas = rgb.copy()
            canvas[support] = (1 - alpha) * rgb[support] + alpha * warped_rgb[support]

        figure, axis = plt.subplots(figsize=figure_size)
        axis.imshow(canvas)
        predicted = self._transform(
            self.output.normalized_homography, self.NORMALIZED_CORNERS
        )
        if show_footprints:
            self._polygon(axis, predicted, predicted_color, "Predicted OCT footprint", line_width)
        mean_error = None
        if self.ground_truth is not None:
            expected = self._transform(self.ground_truth, self.NORMALIZED_CORNERS)
            errors = np.linalg.norm(predicted - expected, axis=1)
            mean_error = float(errors.mean())
            if show_footprints:
                self._polygon(axis, expected, ground_truth_color, "Ground truth", line_width)
            if show_deltas:
                for index, (source, target, error) in enumerate(
                    zip(predicted, expected, errors, strict=True)
                ):
                    axis.plot(
                        [source[0], target[0]], [source[1], target[1]],
                        color=delta_color, linewidth=max(1, line_width * 0.65), linestyle="--",
                    )
                    if annotate_corner_errors:
                        midpoint = (source + target) / 2
                        axis.text(
                            midpoint[0], midpoint[1], f"{index}: {error:.1f}px",
                            color="white", fontsize=9,
                            bbox={"facecolor": delta_color, "alpha": 0.8, "edgecolor": "none", "pad": 2},
                        )
        status = "success" if self.output.registration.success else "FAILED"
        heading = title or f"{self.output.case_id} · {view} · {status}"
        if mean_error is not None:
            heading += f" · mean corner error {mean_error:.1f}px"
        axis.set_title(heading)
        axis.set_xlim(0, width)
        axis.set_ylim(height, 0)
        axis.set_axis_off()
        if show_footprints:
            axis.legend(loc="upper right")
        figure.tight_layout()
        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=180, bbox_inches="tight")
        if display:
            plt.show()
        return figure

    @staticmethod
    def _transform(homography: NDArray[np.float64], points: NDArray[np.float64]) -> NDArray[np.float64]:
        homogeneous = np.column_stack((points, np.ones(len(points))))
        projected = (np.asarray(homography) @ homogeneous.T).T
        return projected[:, :2] / projected[:, 2:3]

    @staticmethod
    def _polygon(axis, points, color: str, label: str, width: float) -> None:
        closed = np.vstack((points, points[0]))
        axis.plot(closed[:, 0], closed[:, 1], color=color, linewidth=width, label=label)
        axis.scatter(points[:, 0], points[:, 1], color=color, s=24, zorder=4)

    @staticmethod
    def _gray_float(image: NDArray[np.generic]) -> NDArray[np.float32]:
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 3:
            array = array[..., :3].mean(axis=2)
        maximum = float(array.max(initial=0))
        if maximum > 1:
            array /= 255.0
        return np.clip(array, 0, 1)

    @classmethod
    def _rgb_float(cls, image: NDArray[np.generic]) -> NDArray[np.float32]:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        array = array[..., :3].astype(np.float32)
        if float(array.max(initial=0)) > 1:
            array /= 255.0
        return np.clip(array, 0, 1)
