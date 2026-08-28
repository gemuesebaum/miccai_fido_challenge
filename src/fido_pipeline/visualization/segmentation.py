"""Visualization of soft or thresholded vessel segmentation results."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from fido_pipeline.segmentation import RepresentationResult

SegmentationView = Literal["raw", "probability", "mask", "overlay", "side_by_side"]


class SegmentationVisualizer:
    """Inspect a vessel probability map alone or against its source image."""

    def __init__(
        self,
        raw_image: NDArray[np.generic],
        segmentation: RepresentationResult | NDArray[np.generic],
    ) -> None:
        self.raw_image = np.asarray(raw_image)
        self.probability = np.asarray(
            segmentation.image if isinstance(segmentation, RepresentationResult) else segmentation,
            dtype=np.float32,
        )
        if self.probability.ndim != 2:
            raise ValueError("segmentation must be a 2D probability or mask image")
        if self.raw_image.shape[:2] != self.probability.shape:
            raise ValueError("raw image and segmentation must have the same spatial shape")

    def show(
        self,
        *,
        view: SegmentationView = "side_by_side",
        threshold: float = 0.5,
        show_soft_probability: bool = True,
        overlay_color: str = "lime",
        overlay_alpha: float = 0.55,
        probability_colormap: str = "magma",
        figure_size: tuple[float, float] = (14.0, 5.0),
        title: str | None = None,
        save_path: str | Path | None = None,
        display: bool = True,
    ) -> Figure:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if not 0 <= overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be in [0, 1]")
        mask = self.probability >= threshold
        panels: list[tuple[NDArray, str, str | None]]
        if view == "raw":
            panels = [(self.raw_image, "Raw image", None)]
        elif view == "probability":
            panels = [(self.probability, "Vessel probability", probability_colormap)]
        elif view == "mask":
            panels = [(mask, f"Binary mask · threshold {threshold:.2f}", "gray")]
        elif view == "overlay":
            panels = [(self._overlay(mask, overlay_color, overlay_alpha), "Mask overlay", None)]
        elif view == "side_by_side":
            representation = self.probability if show_soft_probability else mask
            label = "Vessel probability" if show_soft_probability else f"Binary mask · {threshold:.2f}"
            cmap = probability_colormap if show_soft_probability else "gray"
            panels = [
                (self.raw_image, "Raw image", None),
                (representation, label, cmap),
                (self._overlay(mask, overlay_color, overlay_alpha), "Mask overlay", None),
            ]
        else:
            raise ValueError("view must be raw, probability, mask, overlay, or side_by_side")

        figure, axes = plt.subplots(1, len(panels), figsize=figure_size, squeeze=False)
        for axis, (image, panel_title, cmap) in zip(axes[0], panels, strict=True):
            axis.imshow(image, cmap=cmap if image.ndim == 2 else None, vmin=0, vmax=1)
            axis.set_title(panel_title)
            axis.axis("off")
        if title:
            figure.suptitle(title)
        figure.tight_layout()
        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=180, bbox_inches="tight")
        if display:
            plt.show()
        return figure

    def _overlay(self, mask: NDArray[np.bool_], color: str, alpha: float) -> NDArray[np.float32]:
        from matplotlib.colors import to_rgb

        raw = self.raw_image.astype(np.float32)
        if raw.ndim == 2:
            raw = np.repeat(raw[..., None], 3, axis=2)
        else:
            raw = raw[..., :3]
        if raw.max(initial=0) > 1:
            raw /= 255.0
        output = raw.copy()
        tint = np.asarray(to_rgb(color), dtype=np.float32)
        output[mask] = (1 - alpha) * output[mask] + alpha * tint
        return np.clip(output, 0, 1)
