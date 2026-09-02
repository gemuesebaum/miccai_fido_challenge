"""Backward-compatible analysis of native OCT en-face training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .augmentation import apply_projection_mode
from .datasets import InMemoryNativeOCTProjectionDataset, oct_projection_preset
from .models import (
    FundusHighResolutionConvNeXtUNet, FundusHighResolutionToolUnionConvNeXtUNet,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    FundusNNUNetV2,
    OCTEnfaceConvNeXtUNet,
)
from .segmentation_inference import SegmentationInferenceEngine


class OCTTrainingRunAnalyzer:
    """Load old or current OCT checkpoints and reproduce recorded splits."""

    COLORS = np.asarray([
        (1.00, .20, .20), (.20, 1.00, .30), (.20, .55, 1.00),
        (1.00, .75, .15), (.85, .25, 1.00), (.15, 1.00, 1.00),
    ], dtype=np.float32)

    def __init__(self, run_directory: str | Path) -> None:
        self.run_directory = Path(run_directory).resolve()
        self.metadata = self._read_json("run.json")
        history_path = self.run_directory / "history.json"
        metrics_path = self.run_directory / "metrics.jsonl"
        if history_path.is_file():
            self.history = json.loads(history_path.read_text(encoding="utf-8"))
        elif metrics_path.is_file():
            self.history = [
                json.loads(line) for line in metrics_path.read_text().splitlines() if line
            ]
        else:
            self.history = []
        test_path = self.run_directory / "test.json"
        self.test = (
            json.loads(test_path.read_text(encoding="utf-8"))
            if test_path.is_file() else self.metadata.get("test")
        )
        self.class_names = tuple(
            self.metadata.get("class_names")
            or self.metadata.get("trainer_configuration", {}).get("class_names", ())
        )
        self.case_results: list[dict] | None = None
        self._dataset = None
        self._model = None
        self._device = None
        self._probabilities: dict[str, np.ndarray] = {}
        self._prediction_objects: dict[str, object] = {}

    def analyze(
        self, raw_root: str | Path, *, split: str = "test", device: str = "auto",
        tta: str = "none", threshold: float | Mapping[str, float] | None = None,
        input_mode: str = "all", exclusive_class_indices: tuple[int, ...] = (),
        object_discovery_dilation_px: int = 8,
        show: bool = True,
    ) -> dict:
        rows = self.evaluate_split(
            raw_root, split=split, device=device, threshold=threshold,
            input_mode=input_mode, tta=tta,
            exclusive_class_indices=exclusive_class_indices,
            object_discovery_dilation_px=object_discovery_dilation_px,
        )
        report = {
            "summary": self.summary(), "cases": rows,
            "learning_curves": self.plot_learning_curves(),
            "distribution": self.plot_case_distributions(),
            "representative_cases": self.plot_representative_cases(),
        }
        if show:
            from IPython.display import display
            display(report["summary"])
            for name in ("learning_curves", "distribution", "representative_cases"):
                display(report[name])
        return report

    def _read_json(self, name: str) -> dict:
        path = self.run_directory / name
        if not path.is_file():
            raise FileNotFoundError(f"missing OCT training run file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def summary(self) -> dict:
        checkpoint = self._checkpoint_metadata()
        return {
            "status": self.metadata.get("status"),
            "model": self.metadata.get("model_class", self.metadata.get("model")),
            "epochs": self.metadata.get("completed_epochs", len(self.history)),
            "best_selection_score": self.metadata.get("best_selection_score"),
            "best_checkpoint_epoch": checkpoint.get("epoch"),
            "model_variant": checkpoint.get("model_variant", "legacy/standard"),
            "training_cases": self.metadata.get("training_cases"),
            "validation_cases": self.metadata.get("validation_cases"),
            "test_cases": self.metadata.get("test_cases"),
            "projection_names": self.metadata.get("projection_names"),
            "class_names": self.class_names,
            "class_thresholds": checkpoint.get("class_thresholds"),
            "test_metrics": None if self.test is None else self.test.get("metrics"),
        }

    def _checkpoint_metadata(self) -> dict:
        path = self.run_directory / "best.pt"
        if not path.is_file():
            return {}
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return {
            key: checkpoint.get(key) for key in (
                "epoch", "model_variant", "class_thresholds", "configuration",
            )
        }

    def plot_learning_curves(self, *, figsize=(16, 11)):
        if not self.history:
            raise ValueError("run has no epoch history")
        epochs = np.asarray([row["epoch"] for row in self.history])
        figure, axes = plt.subplots(2, 2, figsize=figsize)
        for split, style in (("train", "-"), ("validation", "-")):
            axes[0, 0].plot(
                epochs, [row[split]["loss"] for row in self.history],
                style, label=split,
            )
            axes[0, 1].plot(
                epochs, [row[split]["mean_dice"] for row in self.history],
                style, label=split,
            )
        if all("validation_ema" in row for row in self.history):
            axes[0, 1].plot(
                epochs, [row["validation_ema"]["mean_dice"] for row in self.history],
                "--", label="validation EMA",
            )
        axes[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
        axes[0, 1].set(title="Mean soft Dice", xlabel="Epoch", ylabel="Dice", ylim=(0, 1))
        axes[0, 0].legend(); axes[0, 1].legend()
        for name in self.class_names:
            axes[1, 0].plot(
                epochs,
                [row["validation"].get("dice_by_class", {}).get(name, np.nan)
                 for row in self.history], label=name,
            )
        axes[1, 0].set(
            title="Validation Dice by native OCT label", xlabel="Epoch",
            ylabel="Dice", ylim=(0, 1),
        )
        axes[1, 0].legend(fontsize=8, ncol=2)
        scores = [row["validation"].get("selection_score", np.nan) for row in self.history]
        axes[1, 1].plot(epochs, scores, label="standard")
        if all("validation_ema" in row for row in self.history):
            axes[1, 1].plot(
                epochs, [row["validation_ema"].get("selection_score", np.nan)
                         for row in self.history], "--", label="EMA",
            )
        axes[1, 1].set(
            title="Checkpoint-selection score", xlabel="Epoch", ylabel="Score", ylim=(0, 1),
        )
        axes[1, 1].legend()
        figure.suptitle(self.run_directory.name); figure.tight_layout()
        return figure

    @torch.inference_mode()
    def evaluate_split(
        self, raw_root: str | Path, *, split: str = "test", device: str = "auto",
        batch_size: int = 4, threshold: float | Mapping[str, float] | None = .5,
        input_mode: str = "all", progress=None, tta: str = "none",
        exclusive_class_indices: tuple[int, ...] = (),
        object_discovery_dilation_px: int = 8,
    ) -> list[dict]:
        if split not in {"training", "validation", "test"}:
            raise ValueError("split must be training, validation, or test")
        checkpoint = torch.load(
            self.run_directory / "best.pt", map_location="cpu", weights_only=False,
        )
        configuration = checkpoint.get("configuration", {})
        checkpoint_names = tuple(configuration.get("class_names", self.class_names))
        if not checkpoint_names:
            raise ValueError("checkpoint does not identify its output classes")
        self.class_names = checkpoint_names
        wanted = tuple(self.metadata.get(f"{split}_case_ids", ()))
        if not wanted:
            raise ValueError(f"run metadata contains no {split}_case_ids")
        label_ids = self.metadata.get("native_label_ids")
        if not label_ids:
            try:
                label_ids = tuple(int(name.removeprefix("label_")) for name in checkpoint_names)
            except ValueError as error:
                raise ValueError("native OCT label IDs are missing from run metadata") from error
        self._dataset = InMemoryNativeOCTProjectionDataset(
            raw_root, label_ids=label_ids, case_ids=wanted, progress=progress,
            projection_specs=oct_projection_preset(
                self.metadata.get("projection_preset", "std_mean_p10")
            ),
        )
        if tuple(self._dataset.class_names) != checkpoint_names:
            raise ValueError(
                f"checkpoint/data classes differ: {checkpoint_names} != "
                f"{self._dataset.class_names}"
            )
        resolved = (
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self._device = torch.device(resolved)
        model_class = {
            "standard": OCTEnfaceConvNeXtUNet,
            "high_resolution": FundusHighResolutionConvNeXtUNet,
            "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
            "high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
            "fsg_net": FSGNet,
            "nnunet_v2": FundusNNUNetV2,
        }.get(self.metadata.get("enface_model_variant", "standard"))
        if model_class is None:
            raise ValueError(
                f"unknown OCT en-face model variant: "
                f"{self.metadata.get('enface_model_variant')}"
            )
        arguments = {"pretrained": False}
        if self.metadata.get("enface_model_variant") == "high_resolution_tool_extent":
            arguments["tool_indices"] = tuple(
                index for index, name in enumerate(checkpoint_names)
                if name in {"forceps", "endoilluminator", "cannula"}
            )
        self._model = model_class(len(checkpoint_names), **arguments)
        self._model.load_state_dict(checkpoint["model"], strict=False)
        self._model.eval().to(self._device)
        shape = tuple(configuration.get("input_shape", (512, 512)))
        thresholds = self._resolve_thresholds(
            threshold, checkpoint.get("class_thresholds", {}), checkpoint_names,
        )
        results = []
        self._probabilities.clear()
        threshold_mapping = {index: value for index, value in enumerate(thresholds)}
        engine = SegmentationInferenceEngine(
            self._model, device=str(self._device), roi_size=None, tta=tta,
            thresholds=threshold_mapping,
            exclusive_class_indices=exclusive_class_indices,
            object_discovery_dilation_px=object_discovery_dilation_px,
        )
        self._prediction_objects.clear()
        for start in range(0, len(self._dataset), batch_size):
            samples = [
                self._dataset[index]
                for index in range(start, min(start + batch_size, len(self._dataset)))
            ]
            source = torch.from_numpy(np.stack([item["input"] for item in samples])).to(self._device)
            source = F.interpolate(source, size=shape, mode="bilinear", align_corners=False)
            source = apply_projection_mode(source, input_mode)
            prediction_objects = [
                engine.predict(item, object_consistency=bool(exclusive_class_indices))
                for item in source
            ]
            probability = np.stack([item.probability for item in prediction_objects])
            target = torch.from_numpy(np.stack([item["target"] for item in samples]))
            target = F.interpolate(target, size=shape, mode="bilinear", align_corners=False).numpy() >= .5
            prediction = np.stack([item.mask for item in prediction_objects])
            for offset, sample in enumerate(samples):
                intersection = np.logical_and(prediction[offset], target[offset]).sum(axis=(1, 2))
                denominator = prediction[offset].sum(axis=(1, 2)) + target[offset].sum(axis=(1, 2))
                dice = np.where(
                    denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.,
                )
                present = target[offset].sum(axis=(1, 2)) > 0
                self._probabilities[sample["case_id"]] = probability[offset]
                self._prediction_objects[sample["case_id"]] = prediction_objects[offset]
                results.append({
                    "case_id": sample["case_id"], "index": start + offset,
                    "dice_by_class": dict(zip(checkpoint_names, dice.tolist(), strict=True)),
                    "mean_dice": float(dice.mean()),
                    "mean_present_dice": float(dice[present].mean()) if present.any() else float(dice.mean()),
                    "primary_class_dice": float(dice[0]),
                    "thresholds": dict(zip(checkpoint_names, thresholds.tolist(), strict=True)),
                })
        self.case_results = sorted(results, key=lambda row: row["case_id"])
        return self.case_results

    @staticmethod
    def _resolve_thresholds(threshold, calibrated, class_names):
        if threshold is None:
            return np.asarray([calibrated.get(name, .5) for name in class_names], np.float32)
        if isinstance(threshold, Mapping):
            return np.asarray([threshold.get(name, .5) for name in class_names], np.float32)
        return np.full(len(class_names), float(threshold), np.float32)

    def plot_case_distributions(self, *, figsize=(15, 5)):
        rows = self._require_results()
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        values = np.asarray([row["mean_present_dice"] for row in rows])
        axes[0].hist(values, bins=np.linspace(0, 1, 21), edgecolor="white")
        axes[0].axvline(np.median(values), color="red", linestyle="--",
                        label=f"median {np.median(values):.3f}")
        axes[0].set(title="Per-case mean present-class Dice", xlabel="Dice", ylabel="Cases")
        axes[0].legend()
        class_values = [[row["dice_by_class"][name] for row in rows] for name in self.class_names]
        axes[1].boxplot(class_values, tick_labels=self.class_names, showfliers=True)
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].set(title="Per-class held-out distribution", ylabel="Hard Dice", ylim=(0, 1))
        figure.tight_layout(); return figure

    def representative_cases(self, *, score: str = "mean_present_dice"):
        rows = sorted(self._require_results(), key=lambda row: row[score])
        return {"worst": rows[0], "median": rows[len(rows) // 2], "best": rows[-1]}

    def plot_representative_cases(
        self, *, score: str = "mean_present_dice", figsize=(20, 13),
    ):
        selected = self.representative_cases(score=score)
        figure, axes = plt.subplots(3, 6, figsize=figsize)
        for row_index, (quality, row) in enumerate(selected.items()):
            sample = self._dataset[row["index"]]
            source = torch.from_numpy(sample["input"])[None]
            source = F.interpolate(source, size=(512, 512), mode="bilinear", align_corners=False)[0].numpy()
            target = torch.from_numpy(sample["target"])[None]
            target = F.interpolate(target, size=(512, 512), mode="bilinear", align_corners=False)[0].numpy() >= .5
            probability = self._probabilities[sample["case_id"]]
            thresholds = np.asarray(list(row["thresholds"].values()))[:, None, None]
            prediction = probability >= thresholds
            truth_color = self._color_mask(target)
            prediction_color = self._color_mask(prediction)
            panels = [
                (source[0], "STD projection", "gray"),
                (source[1], "Mean projection", "gray"),
                (source[2], "P10 shadow", "gray"),
                (truth_color, "Native OCT labels", None),
                (prediction_color, "Prediction", None),
                (probability[0], f"Class 0 probability\nDice={row['primary_class_dice']:.3f}", "magma"),
            ]
            for column, (image, title, cmap) in enumerate(panels):
                axes[row_index, column].imshow(image, cmap=cmap)
                prefix = f"{quality}: {sample['case_id']}\n{score}={row[score]:.3f}\n" if column == 0 else ""
                axes[row_index, column].set_title(prefix + title)
                axes[row_index, column].axis("off")
        figure.tight_layout(); return figure

    def _color_mask(self, mask):
        color = np.zeros((*mask.shape[1:], 3), dtype=np.float32)
        count = np.zeros(mask.shape[1:], dtype=np.float32)
        for index, channel in enumerate(mask):
            color[channel] += self.COLORS[index % len(self.COLORS)]
            count[channel] += 1
        return color / np.maximum(count[..., None], 1)

    def _require_results(self):
        if self.case_results is None:
            raise RuntimeError("call evaluate_split(raw_root) first")
        return self.case_results
