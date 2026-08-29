"""Inputs for recipe benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fido_pipeline.mask_registration import MaskPair


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    pair: MaskPair
    source_points: NDArray[np.float64]
    reference_homography: NDArray[np.float64] | None = None
    reference_points: NDArray[np.float64] | None = None


def segmented_benchmark_case(case, *, moving_shape: tuple[int, int] = (512, 512)) -> BenchmarkCase:
    height, width = moving_shape
    pair = MaskPair(
        fixed=case.stereo_probability,
        moving=case.projection_probability,
        class_names=tuple(case.CLASS_NAMES),
        case_id=case.case_id,
        metadata={"scenario": case.scenario, "frame_id": case.frame_id},
    )
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)
    return BenchmarkCase(
        case_id=case.case_id,
        pair=pair,
        source_points=source,
        reference_homography=case.projection_pixel_to_stereo(moving_shape),
    )
