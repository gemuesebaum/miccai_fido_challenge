"""Structural en-face -> vessel masks -> correspondences -> homography."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fido_pipeline.data import FidoCase
from fido_pipeline.enface import (
    EnfaceGenerator,
    EnfaceOrienter,
    EnfaceResampler,
    EnfaceResult,
    ProjectionGenerator,
    ProjectionSpec,
)
from fido_pipeline.matching import (
    CorrespondenceFilter,
    CorrespondenceProvider,
    MatchResult,
    PassThroughCorrespondenceFilter,
)
from fido_pipeline.registration import (
    AllCorrespondenceHomographyEstimator,
    RegistrationResult,
    TransformEstimator,
)
from fido_pipeline.segmentation import BinaryMaskGenerator, RepresentationGenerator, RepresentationResult


@dataclass(slots=True)
class BinaryMaskRegistrationOutput:
    case_id: str
    enface: EnfaceResult
    microscope_probability: RepresentationResult
    enface_probability: RepresentationResult
    microscope_mask: RepresentationResult
    enface_mask: RepresentationResult
    raw_matches: MatchResult
    filtered_matches: MatchResult
    registration: RegistrationResult
    normalized_homography: NDArray[np.float64]
    total_runtime_ms: float
    stage_runtime_ms: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class BinaryMaskRegistrationPipeline:
    """Register OCT to microscope using interchangeable class-based stages.

    The returned pixel homography maps the oriented/resampled en-face image to
    the microscope image. ``normalized_homography`` maps FIDO OCT coordinates
    in [-1, 1] directly to microscope pixels and is submission-compatible.
    """

    def __init__(
        self,
        *,
        correspondence_provider: CorrespondenceProvider,
        segmenter: RepresentationGenerator | None = None,
        microscope_segmenter: RepresentationGenerator | None = None,
        enface_segmenter: RepresentationGenerator | None = None,
        enface_generator: EnfaceGenerator | None = None,
        projection_spec: ProjectionSpec | None = None,
        orienter: EnfaceOrienter | None = None,
        resampler: EnfaceResampler | None = None,
        mask_generator: BinaryMaskGenerator | None = None,
        correspondence_filter: CorrespondenceFilter | None = None,
        transform_estimator: TransformEstimator | None = None,
    ) -> None:
        if enface_generator is not None and projection_spec is not None:
            raise ValueError("pass either enface_generator or projection_spec, not both")
        self.microscope_segmenter = microscope_segmenter or segmenter
        self.enface_segmenter = enface_segmenter or segmenter
        if self.microscope_segmenter is None or self.enface_segmenter is None:
            raise ValueError(
                "provide segmenter for both modalities, or provide both "
                "microscope_segmenter and enface_segmenter"
            )
        self.correspondence_provider = correspondence_provider
        self.enface_generator = enface_generator or ProjectionGenerator(
            projection_spec or ProjectionSpec("mean", "mean", clahe=False)
        )
        self.orienter = orienter or EnfaceOrienter(
            flip_vertical=True, rotate_quarter_turns=-1
        )
        self.resampler = resampler or EnfaceResampler((512, 512))
        self.mask_generator = mask_generator or BinaryMaskGenerator(0.5)
        self.correspondence_filter = (
            correspondence_filter or PassThroughCorrespondenceFilter()
        )
        self.transform_estimator = (
            transform_estimator or AllCorrespondenceHomographyEstimator()
        )

    def run(self, case: FidoCase) -> BinaryMaskRegistrationOutput:
        started = perf_counter()
        native = self.enface_generator.generate(case)
        enface = self.resampler.resample(self.orienter.orient(native))

        microscope_probability = self.microscope_segmenter.generate(case.microscope_image)
        enface_probability = self.enface_segmenter.generate(enface.image)
        microscope_mask = self.mask_generator.generate(microscope_probability.image)
        enface_mask = self.mask_generator.generate(enface_probability.image)

        raw_matches = self.correspondence_provider.provide(
            microscope_mask.image, enface_mask.image
        )
        filtered_matches = self.correspondence_filter.filter(raw_matches)
        registration = self.transform_estimator.estimate(filtered_matches)
        normalized_homography = self._to_fido_normalized(
            registration.homography, enface, case
        )
        total = (perf_counter() - started) * 1000
        stage_times = {
            "enface": enface.runtime_ms,
            "microscope_segmentation": microscope_probability.runtime_ms,
            "enface_segmentation": enface_probability.runtime_ms,
            "binary_masks": microscope_mask.runtime_ms + enface_mask.runtime_ms,
            "matching": raw_matches.runtime_ms,
            "homography": registration.runtime_ms,
        }
        return BinaryMaskRegistrationOutput(
            case_id=case.case_id,
            enface=enface,
            microscope_probability=microscope_probability,
            enface_probability=enface_probability,
            microscope_mask=microscope_mask,
            enface_mask=enface_mask,
            raw_matches=raw_matches,
            filtered_matches=filtered_matches,
            registration=registration,
            normalized_homography=normalized_homography,
            total_runtime_ms=total,
            stage_runtime_ms=stage_times,
            diagnostics={"ground_truth_available": case.ground_truth is not None},
        )

    @staticmethod
    def _to_fido_normalized(
        pixel_homography: NDArray[np.float64], enface: EnfaceResult, case: FidoCase
    ) -> NDArray[np.float64]:
        axes = case.geometry.enface_axes
        native_height, native_width = (case.oct_volume.shape[axis] for axis in axes)
        native_to_normalized = np.array(
            [[2.0 / native_width, 0, -1], [0, 2.0 / native_height, -1], [0, 0, 1]],
            dtype=np.float64,
        )
        output_to_normalized = native_to_normalized @ enface.transform_to_volume
        result = np.asarray(pixel_homography, dtype=np.float64) @ np.linalg.inv(
            output_to_normalized
        )
        if abs(result[2, 2]) > 1e-12:
            result /= result[2, 2]
        return result
