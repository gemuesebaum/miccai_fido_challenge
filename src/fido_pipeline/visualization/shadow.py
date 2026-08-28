"""Blind visual inspection of structural OCT shadow projections."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fido_pipeline.enface import EnfaceResult
from .core import plot_image_grid


class ShadowProjectionVisualizer:
    """Compare OCT-only projection candidates without labels or ground truth."""

    def show(
        self,
        results: Sequence[EnfaceResult],
        *,
        methods: Sequence[str] | None = None,
        columns: int = 3,
        show_inverted: bool = False,
        figure_title: str = "OCT-only en-face and vessel-shadow candidates",
    ) -> Figure:
        selected = list(results)
        if methods is not None:
            requested = set(methods)
            selected = [result for result in selected if result.method in requested]
            missing = requested - {result.method for result in selected}
            if missing:
                raise KeyError(f"Unknown projection methods: {sorted(missing)}")
        if not selected:
            raise ValueError("no projection results selected")
        images = [1.0 - result.image if show_inverted else result.image for result in selected]
        titles = [
            f"{result.method}\n{result.image.shape} · {result.runtime_ms:.1f} ms"
            for result in selected
        ]
        return plot_image_grid(
            images, titles, columns=columns, cmap="gray", figure_title=figure_title
        )

    def compare_normal_and_inverted(
        self,
        result: EnfaceResult,
        *,
        figure_size: tuple[float, float] = (10, 5),
    ) -> Figure:
        figure, axes = plt.subplots(1, 2, figsize=figure_size)
        axes[0].imshow(result.image, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"{result.method} · normal")
        axes[1].imshow(1.0 - result.image, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"{result.method} · inverted")
        for axis in axes:
            axis.axis("off")
        figure.tight_layout()
        return figure
