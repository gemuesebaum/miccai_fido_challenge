"""Declarative composition of a mask-registration pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from fido_pipeline.registration import TransformEstimator

from .baseclass import (
    CandidateSelector,
    CorrespondenceFilter,
    CorrespondenceProvider,
    FallbackPolicy,
    InitialHomographyProvider,
    MaskHomographyRefiner,
    MaskPairProcessor,
)


@dataclass(frozen=True, slots=True)
class MaskRegistrationRecipe:
    name: str
    mask_processor: MaskPairProcessor
    correspondence_provider: CorrespondenceProvider
    correspondence_filters: tuple[CorrespondenceFilter, ...]
    homography_estimator: TransformEstimator
    refiner: MaskHomographyRefiner
    fallback_policy: FallbackPolicy
    candidate_selector: CandidateSelector
    fallback_provider: InitialHomographyProvider | None = None
    deadline_ms: float | None = 20_000.0
