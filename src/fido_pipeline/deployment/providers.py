"""Composable single-model and ensemble semantic-mask providers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from time import perf_counter

import cv2
import numpy as np

from fido_pipeline.training import ToolObjectConsistencyPostprocessor

from .baseclass import (
    MaskProvider, ModalityPreprocessor, ProbabilityMerger, ProbabilityPostprocessor,
    ProbabilityPredictor,
)
from .models import MaskPrediction


class PassthroughProbabilityPostprocessor(ProbabilityPostprocessor):
    """Do-nothing postprocessor: raw independent per-class probabilities."""

    resolves_identity = False

    def __call__(self, probability: np.ndarray) -> np.ndarray:
        return probability


class ToolConsistencyProbabilityPostprocessor(ProbabilityPostprocessor):
    """The dilate/connected-component/majority-class identity procedure.

    Thin wrapper around ``ToolObjectConsistencyPostprocessor`` exposing it as
    a swappable ``ProbabilityPostprocessor`` object -- the same engine and
    flags (``object_consistency``, ``keep_largest_component``) used in
    training-run analysis, now pluggable into a MaskProvider.
    """

    def __init__(
        self, tool_indices: tuple[int, ...], *, object_consistency: bool = True,
        keep_largest_component: bool = False, discovery_dilation_radius_px: int = 8,
        minimum_component_pixels: int = 8, foreground_threshold: float = .5,
    ) -> None:
        self.object_consistency = bool(object_consistency)
        self.keep_largest_component = bool(keep_largest_component)
        self.resolves_identity = bool(tool_indices) and self.object_consistency
        self._postprocessor = (
            ToolObjectConsistencyPostprocessor(
                tool_indices, foreground_threshold=foreground_threshold,
                discovery_dilation_radius_px=discovery_dilation_radius_px,
                minimum_component_pixels=minimum_component_pixels,
            ) if tool_indices else None
        )

    def __call__(self, probability: np.ndarray) -> np.ndarray:
        if self._postprocessor is None:
            return probability
        return self._postprocessor(
            probability, object_consistency=self.object_consistency,
            keep_largest_component=self.keep_largest_component,
        )


class MeanProbabilityMerger(ProbabilityMerger):
    def merge(self, probabilities: tuple[np.ndarray, ...]) -> np.ndarray:
        if not probabilities:
            raise ValueError("at least one probability prediction is required")
        shape = probabilities[0].shape
        if any(value.shape != shape for value in probabilities):
            raise ValueError("ensemble predictions must have identical shapes")
        return np.mean(np.stack(probabilities), axis=0, dtype=np.float32)


class CompositeMaskProvider(MaskProvider):
    """Merge canonical predictions from disjoint specialist providers."""

    def __init__(self, providers: Sequence[MaskProvider]) -> None:
        if len(providers) < 2:
            raise ValueError("a composite provider requires at least two specialists")
        self.providers = tuple(providers)

    def provide(self, source: np.ndarray) -> MaskPrediction:
        started = perf_counter()
        predictions = tuple(provider.provide(source) for provider in self.providers)
        reference = predictions[0]
        if any(item.class_names != reference.class_names for item in predictions[1:]):
            raise ValueError("specialist providers must emit the same canonical classes")
        if any(item.probability.shape != reference.probability.shape for item in predictions[1:]):
            raise ValueError("specialist providers must emit the same spatial shape")
        if any(not np.allclose(item.source_to_mask, reference.source_to_mask) for item in predictions[1:]):
            raise ValueError("specialist providers disagree about source-to-mask geometry")
        probability = np.maximum.reduce([item.probability for item in predictions])
        mask = np.logical_or.reduce([item.mask for item in predictions])
        return MaskPrediction(
            probability=probability, mask=mask,
            class_names=reference.class_names,
            source_to_mask=reference.source_to_mask,
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "specialist_count": len(predictions),
                "specialists": [item.diagnostics for item in predictions],
            },
        )


class TorchSegmentationPredictor(ProbabilityPredictor):
    """Thin adapter around the existing native-resolution inference engine."""

    def __init__(
        self, model, *, device="auto", roi_size=None, overlap=.5,
        window_batch_size=4, tta="none", input_shape=None, activation="sigmoid",
    ) -> None:
        self.input_shape = None if input_shape is None else tuple(map(int, input_shape))
        from fido_pipeline.training import SegmentationInferenceEngine
        self.engine = SegmentationInferenceEngine(
            model, device=device, roi_size=roi_size, overlap=overlap,
            window_batch_size=window_batch_size, tta=tta, activation=activation,
        )

    def predict_probability(self, image: np.ndarray) -> np.ndarray:
        prepared = np.asarray(image, dtype=np.float32)
        if self.input_shape is not None and prepared.shape[-2:] != self.input_shape:
            height, width = self.input_shape
            prepared = np.stack([
                cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR)
                for channel in prepared
            ]).astype(np.float32)
        return self.engine.predict(prepared, object_consistency=False).raw_probability


class SemanticMaskProvider(MaskProvider):
    """One provider supports both a single predictor and probability ensembles."""

    def __init__(
        self,
        *,
        preprocessor: ModalityPreprocessor,
        predictors: Sequence[ProbabilityPredictor],
        class_names: Sequence[str],
        output_shape: tuple[int, int],
        thresholds: float | Mapping[str, float] = .5,
        merger: ProbabilityMerger | None = None,
        class_mapping: Mapping[str, str] | None = None,
        output_class_names: Sequence[str] | None = None,
        exclusive_tool_classes: Sequence[str] = (),
        object_discovery_dilation_px: int = 8,
        object_consistency: bool = True,
        keep_largest_component: bool = False,
        tool_union_threshold: float = .5,
        postprocessor: ProbabilityPostprocessor | None = None,
        source_to_mask=None,
    ) -> None:
        """``postprocessor`` is an injectable strategy object (Passthrough,
        ToolConsistency, or any custom ``ProbabilityPostprocessor``). Leaving
        it unset preserves the previous fixed behavior: a tool-consistency
        postprocessor when ``exclusive_tool_classes`` is non-empty
        (configurable via ``object_consistency``/``keep_largest_component``),
        otherwise a plain passthrough.
        """
        if not predictors:
            raise ValueError("at least one segmentation predictor is required")
        self.preprocessor = preprocessor
        self.predictors = tuple(predictors)
        self.input_class_names = tuple(class_names)
        self.output_class_names = tuple(output_class_names or class_names)
        self.output_shape = tuple(map(int, output_shape))
        self.thresholds = thresholds
        self.merger = merger or MeanProbabilityMerger()
        self.class_mapping = dict(class_mapping or {
            name: name for name in self.input_class_names
        })
        unknown = set(self.class_mapping) - set(self.input_class_names)
        unknown_outputs = set(self.class_mapping.values()) - set(self.output_class_names)
        if unknown or unknown_outputs:
            raise ValueError(f"invalid class mapping inputs={unknown}, outputs={unknown_outputs}")
        self._tool_indices = tuple(
            self.output_class_names.index(name) for name in exclusive_tool_classes
        )
        self.postprocessor = postprocessor or (
            ToolConsistencyProbabilityPostprocessor(
                self._tool_indices, object_consistency=object_consistency,
                keep_largest_component=keep_largest_component,
                discovery_dilation_radius_px=object_discovery_dilation_px,
                foreground_threshold=tool_union_threshold,
            ) if self._tool_indices else PassthroughProbabilityPostprocessor()
        )
        self._source_to_mask = source_to_mask

    def provide(self, source: np.ndarray) -> MaskPrediction:
        started = perf_counter()
        probability, diagnostics = self.predict_raw_probability(source)
        probability = self.postprocessor(probability)
        thresholds = self._thresholds()
        mask = probability >= thresholds[:, None, None]
        if self.postprocessor.resolves_identity and self._tool_indices:
            tool_indices = np.asarray(self._tool_indices)
            mask[tool_indices] |= probability[tool_indices] > 0
        transform = self._resolve_source_to_mask(source, probability.shape[-2:])
        return MaskPrediction(
            probability=probability, mask=mask,
            class_names=self.output_class_names, source_to_mask=transform,
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics=diagnostics,
        )

    def predict_raw_probability(self, source: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return fused, mapped probabilities before threshold/postprocessing.

        This public boundary lets an HPO job cache expensive ensemble inference
        once on job-local SSD while varying thresholds without changing the
        normal deployment path.
        """
        prepared, diagnostics = self.preprocessor.prepare(source)
        individual = tuple(
            np.asarray(predictor.predict_probability(prepared), dtype=np.float32)
            for predictor in self.predictors
        )
        if any(value.shape[0] != len(self.input_class_names) for value in individual):
            raise ValueError("model output channels do not match configured class_names")
        merged = self._resize(self.merger.merge(individual))
        probability = self._map_classes(merged)
        return probability, {
            **diagnostics, "ensemble_size": len(individual),
            "output_shape": tuple(probability.shape[-2:]),
            "probability_stage": "pre_threshold_pre_object_consistency",
        }

    def _resize(self, probability):
        if probability.shape[-2:] == self.output_shape:
            return np.ascontiguousarray(probability)
        height, width = self.output_shape
        return np.stack([
            cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR)
            for channel in probability
        ]).astype(np.float32)

    def _map_classes(self, probability):
        result = np.zeros((len(self.output_class_names), *probability.shape[-2:]), np.float32)
        for input_name, output_name in self.class_mapping.items():
            source = self.input_class_names.index(input_name)
            target = self.output_class_names.index(output_name)
            result[target] = np.maximum(result[target], probability[source])
        return result

    def _thresholds(self):
        if isinstance(self.thresholds, Mapping):
            return np.asarray([
                self.thresholds.get(name, .5) for name in self.output_class_names
            ], dtype=np.float32)
        return np.full(len(self.output_class_names), float(self.thresholds), np.float32)

    def _resolve_source_to_mask(self, source, mask_shape):
        if callable(self._source_to_mask):
            return np.asarray(self._source_to_mask(source, mask_shape), dtype=np.float64)
        if self._source_to_mask is not None:
            return np.asarray(self._source_to_mask, dtype=np.float64)
        source_shape = source.shape[:2] if source.ndim < 3 or source.shape[-1] in (1, 3, 4) else mask_shape
        source_height, source_width = source_shape
        mask_height, mask_width = mask_shape
        return np.diag((mask_width / source_width, mask_height / source_height, 1.)).astype(np.float64)
