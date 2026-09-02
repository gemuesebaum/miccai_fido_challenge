"""Focused one-case inspection of trained OCT segmentation checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from fido_pipeline.data import FidoDataset
from .datasets import InMemoryNativeOCTProjectionDataset, oct_projection_preset
from .models import (
    FundusHighResolutionConvNeXtUNet, FundusHighResolutionToolUnionConvNeXtUNet,
    FundusNNUNetV2, OCTEnfaceConvNeXtUNet,
)
from .segmentation_inference import SegmentationInferenceEngine


@dataclass(frozen=True, slots=True)
class OCTMaskInspectionResult:
    case_id: str
    projections: np.ndarray
    probability: np.ndarray
    prediction: np.ndarray
    ground_truth: np.ndarray
    class_names: tuple[str, ...]
    thresholds: np.ndarray
    dice_per_class: np.ndarray
    projection_names: tuple[str, ...]


class OCTTestMaskInspector:
    """Load a run once and infer individual held-out cases by index."""
    def __init__(self, run_directory, raw_root, *, scenario="Scenario_10",
                 maximum_cases=10, device="auto", threshold=None):
        self.run_directory, self.raw_root = Path(run_directory), Path(raw_root)
        self.metadata = json.loads((self.run_directory / "run.json").read_text())
        checkpoint_path = next((self.run_directory / name for name in ("best.pt", "final.pt", "latest.pt")
                                if (self.run_directory / name).is_file()), None)
        if checkpoint_path is None:
            raise FileNotFoundError(f"no checkpoint below {self.run_directory}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        configuration = checkpoint.get("configuration", {})
        self.class_names = tuple(configuration.get("class_names", self.metadata.get("class_names", ())))
        if not self.class_names:
            raise ValueError("checkpoint has no class names")
        self.label_ids = tuple(map(int, self.metadata.get("native_label_ids") or
                                   [int(name.removeprefix("label_")) for name in self.class_names]))
        self.projection_specs = oct_projection_preset(
            self.metadata.get("projection_preset", "std_mean_p10")
        )
        raw = FidoDataset(self.raw_root)
        references = [ref for ref in raw.references if ref.scenario.lower() == scenario.lower()
                      and (ref.volume_dir / "Segmentation").is_dir()]
        if not references:
            raise ValueError(f"no native-labelled OCT cases in {scenario}")
        self.case_ids = tuple(ref.case_id for ref in references[:maximum_cases])
        model_type = {"standard": OCTEnfaceConvNeXtUNet,
                      "high_resolution": FundusHighResolutionConvNeXtUNet,
                      "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
                      "nnunet_v2": FundusNNUNetV2}[self.metadata.get("enface_model_variant", "standard")]
        model = model_type(len(self.class_names), pretrained=False)
        model.load_state_dict(checkpoint["model"], strict=False)
        self.input_shape = tuple(configuration.get("input_shape", (512, 512)))
        resolved = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        calibrated = checkpoint.get("class_thresholds", {})
        self.thresholds = np.asarray(
            [float(threshold)] * len(self.class_names) if threshold is not None
            else [float(calibrated.get(name, .5)) for name in self.class_names], np.float32)
        self.engine = SegmentationInferenceEngine(
            model, device=resolved, roi_size=None, tta="none",
            thresholds={i: value for i, value in enumerate(self.thresholds)})

    def inspect(self, index=0):
        case_id = self.case_ids[index]
        dataset = InMemoryNativeOCTProjectionDataset(
            self.raw_root, label_ids=self.label_ids, case_ids=(case_id,),
            projection_specs=self.projection_specs,
        )
        sample = dataset[0]
        source = F.interpolate(torch.from_numpy(sample["input"])[None], size=self.input_shape,
                               mode="bilinear", align_corners=False)[0]
        target = F.interpolate(torch.from_numpy(sample["target"])[None], size=self.input_shape,
                               mode="nearest")[0].numpy() >= .5
        output = self.engine.predict(source, object_consistency=False)
        prediction = output.mask
        intersection = np.logical_and(prediction, target).sum(axis=(1, 2))
        denominator = prediction.sum(axis=(1, 2)) + target.sum(axis=(1, 2))
        dice = np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.)
        return OCTMaskInspectionResult(case_id, source.numpy(), output.probability, prediction,
                                       target, self.class_names, self.thresholds.copy(), dice,
                                       tuple(spec.name for spec in self.projection_specs))


class OCTMaskInspectionVisualizer:
    COLORS = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3]

    def show(self, result, *, show_probabilities=True, figsize=None):
        rows, columns = 2 + len(result.class_names), 4 if show_probabilities else 3
        figure, axes = plt.subplots(rows, columns, figsize=figsize or (5 * columns, 3.4 * rows), squeeze=False)
        for column, name in enumerate(result.projection_names):
            axes[0, column].imshow(result.projections[column], cmap="gray")
            axes[0, column].set_title(f"{name} model input")
        if show_probabilities:
            axes[0, 3].axis("off")
        axes[1, 0].imshow(self._color(result.ground_truth)); axes[1, 0].set_title("All ground-truth classes")
        axes[1, 1].imshow(self._color(result.prediction)); axes[1, 1].set_title("All predicted classes")
        axes[1, 2].imshow(result.projections[0], cmap="gray")
        axes[1, 2].imshow(self._color(result.prediction), alpha=.55); axes[1, 2].set_title("Prediction on STD")
        if show_probabilities:
            axes[1, 3].axis("off")
        for index, name in enumerate(result.class_names):
            row = index + 2
            axes[row, 0].imshow(result.ground_truth[index], cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_title(f"{name}: ground truth")
            axes[row, 1].imshow(result.prediction[index], cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title(f"prediction | Dice={result.dice_per_class[index]:.3f}")
            axes[row, 2].imshow(result.projections[0], cmap="gray")
            axes[row, 2].imshow(np.ma.masked_where(~result.prediction[index], result.prediction[index]),
                                cmap="autumn", alpha=.65); axes[row, 2].set_title("Prediction overlay")
            if show_probabilities:
                image = axes[row, 3].imshow(result.probability[index], cmap="magma", vmin=0, vmax=1)
                axes[row, 3].set_title(f"probability | threshold={result.thresholds[index]:.3f}")
                figure.colorbar(image, ax=axes[row, 3], fraction=.046)
        for axis in axes.flat: axis.set_axis_off()
        figure.suptitle(result.case_id); figure.tight_layout(); plt.show()
        return figure

    def _color(self, mask):
        color, count = np.zeros((*mask.shape[1:], 3), np.float32), np.zeros(mask.shape[1:], np.float32)
        for index, channel in enumerate(mask):
            color[channel] += self.COLORS[index % len(self.COLORS)]; count[channel] += 1
        return color / np.maximum(count[..., None], 1)
