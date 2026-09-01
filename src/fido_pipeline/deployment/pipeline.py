"""End-to-end Task-2 pipeline composed from mask providers and a recipe."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from fido_pipeline.mask_registration import MaskPair, MaskRegistrationPipeline

from .baseclass import MaskProvider
from .models import FidoPipelineResult


class FidoRegistrationPipeline:
    """Raw FIDO pair -> semantic masks -> recipe-driven final homography."""

    def __init__(
        self,
        *,
        fundus_mask_provider: MaskProvider,
        oct_mask_provider: MaskProvider,
        registration_pipeline: MaskRegistrationPipeline,
        fallback_homography: np.ndarray | None = None,
    ) -> None:
        self.fundus_mask_provider = fundus_mask_provider
        self.oct_mask_provider = oct_mask_provider
        self.registration_pipeline = registration_pipeline
        self.fallback_homography = self._valid_homography(
            np.eye(3) if fallback_homography is None else fallback_homography
        )

    def predict(self, oct_volume: np.ndarray, fundus_image: np.ndarray) -> FidoPipelineResult:
        started = perf_counter()
        fundus = oct_prediction = registration = None
        diagnostics = {"stage_runtime_ms": {}}
        try:
            fundus = self.fundus_mask_provider.provide(fundus_image)
            diagnostics["stage_runtime_ms"]["fundus_masks"] = fundus.runtime_ms
            oct_prediction = self.oct_mask_provider.provide(oct_volume)
            diagnostics["stage_runtime_ms"]["oct_masks"] = oct_prediction.runtime_ms
            if fundus.class_names != oct_prediction.class_names:
                raise ValueError("mask providers must emit the same ordered classes")
            pair = MaskPair(
                fixed=fundus.probability, moving=oct_prediction.probability,
                class_names=fundus.class_names,
                metadata={
                    "fixed_source_to_mask": fundus.source_to_mask,
                    "moving_source_to_mask": oct_prediction.source_to_mask,
                },
            )
            registration = self.registration_pipeline.register(pair)
            diagnostics["stage_runtime_ms"]["mask_registration"] = registration.runtime_ms
            # Registration maps OCT-mask pixels to fundus-mask pixels. Convert
            # the official unit-square OCT coordinates directly to source RGB pixels.
            mask_h = self._valid_homography(registration.homography)
            homography = (
                np.linalg.inv(fundus.source_to_mask)
                @ mask_h
                @ oct_prediction.source_to_mask
            )
            homography = self._valid_homography(homography)
            success = bool(registration.success)
        except Exception as error:
            homography = self.fallback_homography.copy()
            success = False
            diagnostics["failure_reason"] = f"{type(error).__name__}: {error}"
        total = (perf_counter() - started) * 1000
        diagnostics["within_20_seconds"] = total <= 20_000
        return FidoPipelineResult(
            homography=homography, success=success, runtime_ms=total,
            fundus_mask=fundus, oct_mask=oct_prediction,
            registration=registration, diagnostics=diagnostics,
        )

    def infer(self, oct_volume: np.ndarray, fundus_image: np.ndarray) -> np.ndarray:
        """Challenge-facing convenience API returning only the 3x3 matrix."""
        return self.predict(oct_volume, fundus_image).homography

    @staticmethod
    def _valid_homography(value):
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        scale = matrix[2, 2]
        if abs(scale) > 1e-12:
            matrix = matrix / scale
        if abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("homography must be nonsingular")
        return np.ascontiguousarray(matrix)
