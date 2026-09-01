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
