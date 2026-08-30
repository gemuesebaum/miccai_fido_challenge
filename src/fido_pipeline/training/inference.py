"""CPU-first inference for the trained OCT en-face segmentation model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fido_pipeline.data import FidoCase
from fido_pipeline.enface import ProjectionGenerator

from .augmentation import ProjectionInputMode, apply_projection_mode
from .datasets import InMemoryOCTProjectionDataset
from .models import OCTEnfaceConvNeXtUNet


@dataclass(frozen=True, slots=True)
class OCTSegmentationInferenceResult:
    probability: np.ndarray
    native_probability: np.ndarray
    class_names: tuple[str, ...]
    projection_names: tuple[str, ...]
    runtime_ms: float
    device: str
    input_mode: str


class OCTSegmentationInferenceEngine:
    CLASS_NAMES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")

    def __init__(
        self, checkpoint: str | Path | None = None, *, device: str = "cpu",
        input_mode: ProjectionInputMode = "all", model=None,
        output_shape: tuple[int, int] = (512, 512), cpu_threads: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for OCT segmentation but unavailable")
        if self.device.type == "cpu" and cpu_threads is not None:
            torch.set_num_threads(int(cpu_threads))
        self.input_mode = input_mode
        self.output_shape = tuple(output_shape)
        payload = None
        if checkpoint is not None:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        configuration = {} if payload is None else payload.get("configuration", {})
        self.class_names = tuple(configuration.get("class_names", self.CLASS_NAMES))
        self.model = model or OCTEnfaceConvNeXtUNet(len(self.class_names), pretrained=False)
        if payload is not None:
            self.model.load_state_dict(payload["model"], strict=False)
        self.class_thresholds = {
            name: float(payload.get("class_thresholds", {}).get(name, .5))
            for name in self.class_names
        } if payload is not None else {name: .5 for name in self.class_names}
        self.model.eval().to(self.device)
        self.projection_specs = InMemoryOCTProjectionDataset.DEFAULT_PROJECTIONS

    @torch.inference_mode()
    def predict(self, case: FidoCase) -> OCTSegmentationInferenceResult:
        started = perf_counter()
        projections = np.stack([
            ProjectionGenerator(specification).generate(case).image
            for specification in self.projection_specs
        ]).astype(np.float32)
        source = torch.from_numpy(projections)[None].to(self.device)
        source = F.interpolate(source, size=self.output_shape, mode="bilinear", align_corners=False)
        source = apply_projection_mode(source, self.input_mode)
        probability = torch.sigmoid(self.model(source))[0].float().cpu().numpy()
        native_shape = projections.shape[1:]
        native = np.stack([
            cv2.resize(channel, (native_shape[1], native_shape[0]), interpolation=cv2.INTER_LINEAR)
            for channel in probability
        ]).astype(np.float32)
        return OCTSegmentationInferenceResult(
            probability=np.ascontiguousarray(probability),
            native_probability=np.ascontiguousarray(native),
            class_names=self.class_names,
            projection_names=tuple(spec.name for spec in self.projection_specs),
            runtime_ms=(perf_counter() - started) * 1000,
            device=str(self.device), input_mode=self.input_mode,
        )
