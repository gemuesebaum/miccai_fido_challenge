"""Replaceable stage interfaces for the mask-registration pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from fido_pipeline.matching import MatchResult
from fido_pipeline.registration import RegistrationResult

from .models import AugmentedImagePair, ImagePair, MaskPair, PipelineContext


class MaskPairProcessor(ABC):
    @abstractmethod
    def process(self, pair: MaskPair) -> MaskPair: ...


class MaskRepresentationBuilder(ABC):
    @abstractmethod
    def build(self, pair: MaskPair) -> ImagePair: ...


class TestTimeAugmentation(ABC):
    @abstractmethod
    def generate(self, images: ImagePair) -> Sequence[AugmentedImagePair]: ...


class CorrespondenceProvider(ABC):
    @abstractmethod
    def provide(self, pair: MaskPair) -> MatchResult: ...


class CorrespondenceFilter(ABC):
    @abstractmethod
    def filter(self, correspondences: MatchResult) -> MatchResult: ...

    def filter_for_pair(self, correspondences: MatchResult, pair: MaskPair) -> MatchResult:
        """Pair-aware hook; ordinary confidence filters ignore the mask pair."""
        return self.filter(correspondences)


class MaskHomographyRefiner(ABC):
    @abstractmethod
    def refine(self, pair: MaskPair, initial: RegistrationResult) -> RegistrationResult: ...


class InitialHomographyProvider(ABC):
    @abstractmethod
    def provide(self, pair: MaskPair) -> RegistrationResult: ...


class FallbackPolicy(ABC):
    @abstractmethod
    def should_run(self, context: PipelineContext, remaining_ms: float | None) -> bool: ...


class CandidateSelector(ABC):
    @abstractmethod
    def select(self, pair: MaskPair, candidates: Sequence[RegistrationResult]) -> RegistrationResult: ...
