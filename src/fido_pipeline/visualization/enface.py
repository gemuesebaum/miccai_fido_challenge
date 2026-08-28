from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fido_pipeline.data.models import FidoCase
from fido_pipeline.enface.baseclass import EnfaceResult
from .core import plot_image_grid, plot_projection_bank, plot_runtime_breakdown


class EnfaceVisualizer:
    """Notebook-oriented visual analysis for OCT-to-en-face experiments."""

    def __init__(self, *, cmap: str = "gray", dpi: int = 160):
        self.cmap = cmap
        self.dpi = dpi

    def bscans(
        self,
        case: FidoCase,
        indices: Sequence[int] | None = None,
        *,
        columns: int = 4,
    ) -> Figure:
        slow_axis = self._slow_scan_axis(case)
        count = case.oct_volume.shape[slow_axis]
        selected = list(indices or np.linspace(0, count - 1, 8, dtype=int))
        images = [np.take(case.oct_volume, index, axis=slow_axis) for index in selected]
        return plot_image_grid(
            images,
            [f"B-scan {index}" for index in selected],
            columns=columns,
            cmap=self.cmap,
            figure_title=f"{case.case_id} · OCT {case.oct_volume.shape} · axes {case.geometry.axis_order}",
        )

    def projection_bank(
        self,
        case: FidoCase,
        results: Sequence[EnfaceResult],
        *,
        columns: int = 3,
    ) -> Figure:
        return plot_projection_bank(results, reference=case.microscope_image, columns=columns)

    def selected(
        self,
        case: FidoCase,
        results: Sequence[EnfaceResult],
        methods: Sequence[str],
    ) -> Figure:
        lookup = {result.method: result for result in results}
        missing = [method for method in methods if method not in lookup]
        if missing:
            raise KeyError(f"Unknown en-face methods: {missing}; available: {sorted(lookup)}")
        images = [case.microscope_image, *[lookup[method].image for method in methods]]
        titles = [
            f"microscope · {case.microscope_image.shape[:2]}",
            *[f"{method} · {lookup[method].image.shape}" for method in methods],
        ]
        return plot_image_grid(images, titles, columns=len(images), cmap=self.cmap)

    def runtimes(self, results: Sequence[EnfaceResult]) -> Figure:
        return plot_runtime_breakdown({result.method: result.runtime_ms for result in results})

    def save(self, figure: Figure, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=self.dpi, bbox_inches="tight")
        return destination

    @staticmethod
    def close(figure: Figure) -> None:
        plt.close(figure)

    @staticmethod
    def _slow_scan_axis(case: FidoCase) -> int:
        if "slow_scan" in case.geometry.axis_order:
            return case.geometry.axis_order.index("slow_scan")
        return next(index for index in range(3) if index != case.geometry.axial_axis)

