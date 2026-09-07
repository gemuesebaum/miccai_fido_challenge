"""Small interfaces for the tool-keypoint registration pipeline, one per
pluggable step -- the same small-ABC-per-step convention
``deployment/baseclass.py`` already uses (``MaskProvider``,
``ProbabilityPredictor``, etc.). Each stage of the parallel CF/OCT chain
(segmentation -> keypoint extraction -> tip definition -> ray estimation)
is one of these, so a deviation (a different ``TipDefiner``, a different
``Registrar`` objective) is a drop-in replacement, not a rewrite.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .results import KeypointResult, ModalityResult, RayResult, RegistrationFit, TipResult


class ToolSegmenter(ABC):
    """Produce a canonical semantic mask prediction for one modality (mirrors
    ``deployment.MaskProvider``, plus a single-class convenience accessor
    since every step downstream only ever wants one tool's mask)."""

    @abstractmethod
    def segment(self, source: np.ndarray):  # -> fido_pipeline.deployment.MaskPrediction
        raise NotImplementedError

    @abstractmethod
    def tool_mask(self, prediction, tool_name: str, *, native_orientation: bool = True) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def tool_probability(self, prediction, tool_name: str, *, native_orientation: bool = True) -> np.ndarray:
        raise NotImplementedError


class KeypointExtractor(ABC):
    """A loaded tip/junction heatmap model. CF's takes the raw image, OCT's
    takes a mask, so ``extract``'s signature is deliberately left to each
    concrete extractor rather than fixed here."""

    @abstractmethod
    def extract(self, *args, **kwargs) -> KeypointResult:
        raise NotImplementedError


class TipDefiner(ABC):
    """Turn one channel's raw keypoint candidate(s) into a definite tip point."""

    @abstractmethod
    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        raise NotImplementedError


class RayEstimator(ABC):
    """A local, tip-anchored direction estimate read off a tool mask."""

    @abstractmethod
    def estimate(self, mask: np.ndarray, tip: np.ndarray) -> RayResult:
        raise NotImplementedError


class Registrar(ABC):
    """Combine both modalities' (mask, tip, ray) into one working-space homography."""

    @abstractmethod
    def fit(self, cf: ModalityResult, oct_: ModalityResult) -> RegistrationFit:
        raise NotImplementedError
