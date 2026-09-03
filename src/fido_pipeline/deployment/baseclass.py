"""Small interfaces used by the final Task-2 inference pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .models import MaskPrediction


class ProbabilityPredictor(ABC):
    """A loaded model that maps one prepared image to CxHxW probabilities."""

    @abstractmethod
    def predict_probability(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ModalityPreprocessor(ABC):
    """Convert a raw challenge input into the tensor consumed by a segmenter."""

    @abstractmethod
    def prepare(self, source: np.ndarray) -> tuple[np.ndarray, dict]:
        raise NotImplementedError


class MaskProvider(ABC):
    """Produce a canonical semantic mask prediction for one modality."""

    @abstractmethod
    def provide(self, source: np.ndarray) -> MaskPrediction:
        raise NotImplementedError


class ProbabilityMerger(ABC):
    @abstractmethod
    def merge(self, probabilities: tuple[np.ndarray, ...]) -> np.ndarray:
        raise NotImplementedError


class ProbabilityPostprocessor(ABC):
    """A swappable mask cleanup strategy applied inside a MaskProvider.

    Implementations transform one CxHxW probability array (same shape and
    class order in and out). ``resolves_identity`` tells the caller whether
    this postprocessor already committed some pixels to one exclusive class
    identity -- if so, a resolved pixel must survive its own re-threshold
    even when the probability mass there sits below that class's calibrated
    bar (see the "punched hole" comment in SemanticMaskProvider.provide).
    """

    resolves_identity: bool = False

    @abstractmethod
    def __call__(self, probability: np.ndarray) -> np.ndarray:
        raise NotImplementedError
