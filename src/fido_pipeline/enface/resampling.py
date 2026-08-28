"""Geometry-aware resampling for anisotropically sampled en-face images."""

from __future__ import annotations

import cv2
import numpy as np

from .baseclass import EnfaceResult


class EnfaceResampler:
    """Resample en-face pixels while retaining output-to-source coordinates."""

    def __init__(self, output_shape: tuple[int, int] = (512, 512)) -> None:
        if len(output_shape) != 2 or any(value <= 0 for value in output_shape):
            raise ValueError("output_shape must be a positive (height, width) pair")
        self.output_shape = tuple(map(int, output_shape))

    def resample(self, result: EnfaceResult) -> EnfaceResult:
        source_height, source_width = result.image.shape
        target_height, target_width = self.output_shape
        interpolation = (
            cv2.INTER_AREA
            if target_height < source_height or target_width < source_width
            else cv2.INTER_LINEAR
        )
        image = cv2.resize(
            result.image, (target_width, target_height), interpolation=interpolation
        ).astype(np.float32, copy=False)
        # Homogeneous output pixel -> original en-face pixel coordinates.
        output_to_source = np.array(
            [
                [source_width / target_width, 0.0, 0.0],
                [0.0, source_height / target_height, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return EnfaceResult(
            image=np.ascontiguousarray(image),
            method=f"{result.method}_resampled_{target_height}x{target_width}",
            source_shape=result.source_shape,
            transform_to_volume=result.transform_to_volume @ output_to_source,
            runtime_ms=result.runtime_ms,
            diagnostics={
                **result.diagnostics,
                "pre_resample_shape": result.image.shape,
                "output_shape": self.output_shape,
                "output_to_source": output_to_source,
                "reason": "FIDO homography uses a normalized square en-face domain",
            },
        )
