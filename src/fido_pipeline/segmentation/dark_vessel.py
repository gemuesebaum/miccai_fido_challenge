"""Conventional segmentation of dark vessels in structural en-face OCT."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .baseclass import RepresentationGenerator, RepresentationResult


class DarkVesselSegmenter(RepresentationGenerator):
    """Extract dark curvilinear structures with multiscale black top-hats.

    This deliberately avoids learned preprocessing and CLAHE. Adaptive
    thresholding is applied to the bright vessel-response image produced by
    morphological black top-hat filters.
    """

    def __init__(
        self,
        *,
        vessel_diameters: tuple[int, ...] = (5, 9, 15),
        gaussian_sigma: float = 1.0,
        adaptive_block_size: int = 31,
        adaptive_c: float = 2.0,
        minimum_component_area: int = 20,
    ) -> None:
        if not vessel_diameters:
            raise ValueError("vessel_diameters must not be empty")
        if any(size < 3 or size % 2 == 0 for size in vessel_diameters):
            raise ValueError("vessel diameters must be odd integers >= 3")
        if gaussian_sigma < 0:
            raise ValueError("gaussian_sigma must be non-negative")
        if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer >= 3")
        if minimum_component_area < 0:
            raise ValueError("minimum_component_area must be non-negative")
        self.vessel_diameters = tuple(int(value) for value in vessel_diameters)
        self.gaussian_sigma = float(gaussian_sigma)
        self.adaptive_block_size = int(adaptive_block_size)
        self.adaptive_c = float(adaptive_c)
        self.minimum_component_area = int(minimum_component_area)

    def generate(self, image: NDArray[np.generic]) -> RepresentationResult:
        started = perf_counter()
        gray = self._gray_uint8(image)
        denoised = gray if self.gaussian_sigma == 0 else cv2.GaussianBlur(
            gray, (0, 0), sigmaX=self.gaussian_sigma, sigmaY=self.gaussian_sigma
        )
        responses = []
        for diameter in self.vessel_diameters:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
            responses.append(cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, kernel))
        response = np.maximum.reduce(responses)
        response = self._robust_uint8(response)

        maximum_block = min(response.shape)
        if maximum_block % 2 == 0:
            maximum_block -= 1
        block_size = min(self.adaptive_block_size, maximum_block)
        if block_size < 3:
            raise ValueError("input image is too small for adaptive thresholding")
        mask = cv2.adaptiveThreshold(
            response,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            self.adaptive_c,
        )
        if self.minimum_component_area > 1:
            mask = self._remove_small_components(mask, self.minimum_component_area)
        binary = (mask > 0).astype(np.float32)
        return RepresentationResult(
            image=np.ascontiguousarray(binary),
            kind="dark_vessel_adaptive_mask",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "vessel_diameters": self.vessel_diameters,
                "gaussian_sigma": self.gaussian_sigma,
                "adaptive_block_size": block_size,
                "adaptive_c": self.adaptive_c,
                "minimum_component_area": self.minimum_component_area,
                "foreground_fraction": float(binary.mean()),
            },
        )

    @staticmethod
    def _gray_uint8(image: NDArray[np.generic]) -> NDArray[np.uint8]:
        array = np.asarray(image)
        if array.ndim == 3:
            array = array[..., :3].mean(axis=2)
        if array.ndim != 2:
            raise ValueError(f"image must be H×W or H×W×C, got {array.shape}")
        array = np.nan_to_num(array.astype(np.float32), nan=0.0)
        if array.max(initial=0) <= 1:
            array *= 255
        return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))

    @staticmethod
    def _robust_uint8(response: NDArray[np.uint8]) -> NDArray[np.uint8]:
        low, high = np.percentile(response, (1, 99.5))
        if high <= low:
            return np.zeros(response.shape, dtype=np.uint8)
        normalized = np.clip((response.astype(np.float32) - low) / (high - low), 0, 1)
        return np.round(normalized * 255).astype(np.uint8)

    @staticmethod
    def _remove_small_components(mask: NDArray[np.uint8], minimum_area: int) -> NDArray[np.uint8]:
        count, labels, statistics, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(count, dtype=bool)
        keep[1:] = statistics[1:, cv2.CC_STAT_AREA] >= minimum_area
        return (keep[labels].astype(np.uint8) * 255)
