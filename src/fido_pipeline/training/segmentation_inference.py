"""Shared native-resolution inference for fundus and OCT segmenters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import torch

from .tool_consistency import ToolConsistencyDiagnostics, ToolObjectConsistencyPostprocessor


TTAMode = Literal["none", "horizontal", "flip4"]
Activation = Literal["sigmoid", "background_reference_softmax"]


@dataclass(frozen=True, slots=True)
class SegmentationPrediction:
    raw_probability: np.ndarray
    probability: np.ndarray
    mask: np.ndarray
    tta: TTAMode
    object_consistency: bool
    keep_largest_component: bool = False
    tool_diagnostics: ToolConsistencyDiagnostics | None = None
    # Thresholded straight off raw_probability, before any postprocessing --
    # lets callers show a before/after comparison whenever postprocessing ran.
    raw_mask: np.ndarray | None = None


class SegmentationInferenceEngine:
    """Sliding-window inference with optional flip TTA and exclusivity."""

    def __init__(
        self, model, *, device: str = "auto", roi_size: tuple[int, int] | None = None,
        overlap: float = .5, window_batch_size: int = 4, tta: TTAMode = "none",
        thresholds: float | Mapping[int, float] = .5,
        exclusive_class_indices: tuple[int, ...] = (),
        minimum_component_pixels: int = 8,
        object_discovery_dilation_px: int = 8,
        activation: Activation = "sigmoid",
    ) -> None:
        resolved = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self.device = torch.device(resolved)
        self.model = model.eval().to(self.device)
        self.roi_size = roi_size
        self.overlap = float(overlap)
        self.window_batch_size = int(window_batch_size)
        self.tta = tta
        self.thresholds = thresholds
        if activation not in ("sigmoid", "background_reference_softmax"):
            raise ValueError(f"unknown activation: {activation}")
        self.activation = activation
        self.exclusive_class_indices = tuple(exclusive_class_indices)
        self.postprocessor = (
            ToolObjectConsistencyPostprocessor(
                self.exclusive_class_indices,
                minimum_component_pixels=minimum_component_pixels,
                discovery_dilation_radius_px=object_discovery_dilation_px,
            ) if self.exclusive_class_indices else None
        )
        if tta not in {"none", "horizontal", "flip4"}:
            raise ValueError("tta must be none, horizontal, or flip4")

    @torch.inference_mode()
    def predict(
        self, image: np.ndarray | torch.Tensor, *,
        object_consistency: bool = True, keep_largest_component: bool = False,
    ):
        source = torch.as_tensor(image, dtype=torch.float32, device=self.device)
        if source.ndim == 3:
            source = source[None]
        if source.ndim != 4 or source.shape[0] != 1:
            raise ValueError("one image with shape CxHxW or 1xCxHxW is required")
        transforms = [()]
        if self.tta == "horizontal":
            transforms.append((-1,))
        elif self.tta == "flip4":
            transforms.extend([(-1,), (-2,), (-2, -1)])
        predictions = []
        for dimensions in transforms:
            augmented = torch.flip(source, dimensions) if dimensions else source
            logits = self._infer(augmented)
            probability = self._activate(logits)
            predictions.append(torch.flip(probability, dimensions) if dimensions else probability)
        raw = torch.stack(predictions).mean(0)[0].float().cpu().numpy()
        probability = raw
        tool_diagnostics = None
        consistency_applied = bool(object_consistency and self.postprocessor is not None)
        largest_component_applied = bool(keep_largest_component and self.postprocessor is not None)
        if consistency_applied or largest_component_applied:
            probability, tool_diagnostics = self.postprocessor(
                raw, object_consistency=consistency_applied,
                keep_largest_component=largest_component_applied,
                return_diagnostics=True,
            )
        thresholds = self._threshold_array(probability.shape[0])
        raw_mask = raw >= thresholds[:, None, None]
        mask = probability >= thresholds[:, None, None]
        if consistency_applied:
            # The postprocessor already committed each unionized pixel to one
            # tool identity (zeroing every other channel there). Re-thresholding
            # a resolved pixel against that class's own calibrated bar punches
            # holes in an otherwise-correct object whenever the bar sits above
            # the postprocessor's 0.5 discovery threshold (e.g. endoilluminator
            # at 0.675). A resolved pixel counts regardless of that bar.
            tool_indices = np.asarray(self.postprocessor.tool_indices)
            mask[tool_indices] |= probability[tool_indices] > 0
        return SegmentationPrediction(
            raw_probability=raw, probability=probability,
            mask=mask,
            tta=self.tta, object_consistency=consistency_applied,
            keep_largest_component=largest_component_applied,
            tool_diagnostics=tool_diagnostics,
            raw_mask=raw_mask,
        )

    def _activate(self, logits):
        if self.activation == "sigmoid":
            return torch.sigmoid(logits)
        # Mirrors ExclusiveClassSegmentationLoss's fixed zero-logit background
        # reference: softmax is shift-invariant, so this recovers exactly the
        # distribution the model was trained against without needing an
        # explicit background output channel.
        background = torch.zeros_like(logits[:, :1])
        augmented = torch.cat([background, logits], dim=1)
        return torch.softmax(augmented, dim=1)[:, 1:]

    def _infer(self, source):
        if self.roi_size is None or all(
            size <= roi for size, roi in zip(source.shape[-2:], self.roi_size, strict=True)
        ):
            return self.model(source)
        from monai.inferers import sliding_window_inference
        return sliding_window_inference(
            source, self.roi_size, self.window_batch_size, self.model,
            overlap=self.overlap, mode="gaussian", sigma_scale=.125,
        )

    def _threshold_array(self, classes: int):
        if isinstance(self.thresholds, Mapping):
            return np.asarray([self.thresholds.get(index, .5) for index in range(classes)])
        return np.full(classes, float(self.thresholds), dtype=np.float32)
