"""Explicit conversion of soft segmentation probabilities to binary masks."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .baseclass import RepresentationGenerator, RepresentationResult


class BinaryMaskGenerator(RepresentationGenerator):
    def __init__(self, threshold: float = 0.5) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = float(threshold)

    def generate(self, image: NDArray[np.generic]) -> RepresentationResult:
        started = perf_counter()
        probability = np.asarray(image, dtype=np.float32)
        if probability.ndim != 2:
            raise ValueError("probability image must be H×W")
        mask = (probability >= self.threshold).astype(np.float32)
        return RepresentationResult(
            image=np.ascontiguousarray(mask),
            kind="binary_vessel_mask",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "threshold": self.threshold,
                "foreground_fraction": float(mask.mean()),
            },
        )
