"""Analysis and qualitative review of independent fundus training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from .datasets import InMemoryNativeFundusDataset
from .models import FundusConvNeXtUNet


class FundusTrainingRunAnalyzer:
    """Read one run directory and reproduce held-out per-case predictions."""

    COLORS = np.asarray([
        (1.00, .20, .20), (.20, 1.00, .30), (.20, .55, 1.00),
        (1.00, .75, .15), (.85, .25, 1.00),
    ], dtype=np.float32)

    def __init__(self, run_directory: str | Path) -> None:
        self.run_directory = Path(run_directory).resolve()
        self.metadata = self._read_json("run.json")
        history_path = self.run_directory / "history.json"
        if history_path.is_file():
            self.history = json.loads(history_path.read_text(encoding="utf-8"))
        else:
            metrics = self.run_directory / "metrics.jsonl"
            self.history = [json.loads(line) for line in metrics.read_text().splitlines() if line]
        test_path = self.run_directory / "test.json"
        self.test = json.loads(test_path.read_text()) if test_path.is_file() else self.metadata.get("test")
        self.class_names = tuple(
            self.metadata.get("class_names")
            or self.metadata.get("trainer_configuration", {}).get("class_names", ())
        )
        self.case_results: list[dict] | None = None
        self._dataset = None
        self._model = None
        self._device = None
        self._cached_split: str | None = None
        self._cached_probabilities: np.ndarray | None = None
        self._cached_targets: np.ndarray | None = None
        self._cached_valid: np.ndarray | None = None

    def _read_json(self, name: str) -> dict:
        path = self.run_directory / name
        if not path.is_file():
            raise FileNotFoundError(f"missing training run file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def summary(self) -> dict:
        return {
            "status": self.metadata.get("status"),
            "model": self.metadata.get("model_class", self.metadata.get("model")),
            "epochs": self.metadata.get("completed_epochs", len(self.history)),
            "best_selection_score": self.metadata.get("best_selection_score"),
            "training_cases": self.metadata.get("training_cases"),
            "validation_cases": self.metadata.get("validation_cases"),
            "test_cases": self.metadata.get("test_cases"),
            "class_names": self.class_names,
            "test_metrics": None if self.test is None else self.test.get("metrics"),
        }

    def plot_learning_curves(self, *, figsize=(15, 10)):
        if not self.history:
            raise ValueError("run has no epoch history")
        epochs = np.asarray([row["epoch"] for row in self.history])
        figure, axes = plt.subplots(2, 2, figsize=figsize)
        axes[0, 0].plot(epochs, [row["train"]["loss"] for row in self.history], label="train")
        axes[0, 0].plot(epochs, [row["validation"]["loss"] for row in self.history], label="validation")
        axes[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss"); axes[0, 0].legend()
        axes[0, 1].plot(epochs, [row["train"]["mean_dice"] for row in self.history], label="train")
        axes[0, 1].plot(epochs, [row["validation"]["mean_dice"] for row in self.history], label="validation")
        axes[0, 1].set(title="Mean Dice", xlabel="Epoch", ylabel="Dice", ylim=(0, 1)); axes[0, 1].legend()
        for name in self.class_names:
            values = [row["validation"]["dice_by_class"].get(name, np.nan) for row in self.history]
            axes[1, 0].plot(epochs, values, label=name)
        axes[1, 0].set(title="Validation Dice by class", xlabel="Epoch", ylabel="Dice", ylim=(0, 1))
        axes[1, 0].legend(fontsize=8, ncol=2)
        axes[1, 1].plot(epochs, [row["validation"]["selection_score"] for row in self.history])
        best_epoch = int(np.argmax([row["validation"]["selection_score"] for row in self.history]))
        axes[1, 1].scatter(epochs[best_epoch], self.history[best_epoch]["validation"]["selection_score"], color="red", label="best")
        axes[1, 1].set(title="Checkpoint-selection score", xlabel="Epoch", ylabel="Score", ylim=(0, 1)); axes[1, 1].legend()
        figure.suptitle(self.run_directory.name)
        figure.tight_layout()
        return figure

    @torch.inference_mode()
    def evaluate_test_cases(
        self, raw_root: str | Path, *, device: str = "auto", batch_size: int = 4,
        threshold: float = .5,
    ) -> list[dict]:
        resolved = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self._device = torch.device(resolved)
        self._dataset = InMemoryNativeFundusDataset(raw_root)
        checkpoint = torch.load(self.run_directory / "best.pt", map_location="cpu", weights_only=False)
        checkpoint_names = tuple(checkpoint["configuration"]["class_names"])
        if checkpoint_names != self._dataset.class_names:
            raise ValueError(f"checkpoint/data classes differ: {checkpoint_names} != {self._dataset.class_names}")
        self.class_names = checkpoint_names
        self._model = FundusConvNeXtUNet(len(self.class_names), pretrained=False)
        self._model.load_state_dict(checkpoint["model"], strict=False)
        self._model.eval().to(self._device)
        wanted = set(self.metadata.get("test_case_ids", ()))
        indices = [index for index, case_id in enumerate(self._dataset.case_ids) if case_id in wanted]
        if not indices:
            raise ValueError("none of the run's held-out test case IDs exist below raw_root")
        results = []
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            samples = [self._dataset[index] for index in batch_indices]
            source = torch.from_numpy(np.stack([sample["input"] for sample in samples])).to(self._device)
            target = np.stack([sample["target"] for sample in samples]).astype(bool)
            probability = torch.sigmoid(self._model(source)).cpu().numpy()
            prediction = probability >= threshold
            for offset, sample in enumerate(samples):
                intersection = np.logical_and(prediction[offset], target[offset]).sum(axis=(1, 2))
                denominator = prediction[offset].sum(axis=(1, 2)) + target[offset].sum(axis=(1, 2))
                dice = np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.)
                present = target[offset].sum(axis=(1, 2)) > 0
                results.append({
                    "case_id": sample["case_id"],
                    "index": batch_indices[offset],
                    "dice_by_class": dict(zip(self.class_names, dice.tolist(), strict=True)),
                    "mean_dice": float(dice.mean()),
                    "mean_present_dice": float(dice[present].mean()) if present.any() else float(dice.mean()),
                    "vessel_dice": float(dice[self.class_names.index("vessels")]),
                })
        self.case_results = sorted(results, key=lambda row: row["case_id"])
        return self.case_results

    def plot_case_distribution(self, *, score: str = "mean_present_dice", figsize=(13, 4)):
        results = self._require_case_results()
        values = np.asarray([row[score] for row in results])
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        axes[0].hist(values, bins=np.linspace(0, 1, 21), edgecolor="white")
        axes[0].axvline(np.median(values), color="red", linestyle="--", label=f"median {np.median(values):.3f}")
        axes[0].set(title=f"Held-out {score}", xlabel="Dice", ylabel="Cases"); axes[0].legend()
        axes[1].scatter(
            [row["vessel_dice"] for row in results],
            [row["mean_present_dice"] for row in results], alpha=.75,
        )
        axes[1].set(title="Vessel versus overall performance", xlabel="Vessel Dice", ylabel="Mean present-class Dice", xlim=(0, 1), ylim=(0, 1))
        figure.tight_layout()
        return figure

    @torch.inference_mode()
    def cache_predictions(
        self, raw_root: str | Path, *, split: str = "validation",
        device: str = "auto", batch_size: int = 4,
    ) -> int:
        """Infer a recorded split once and retain probabilities for cheap sweeps."""
        if split not in {"training", "validation", "test"}:
            raise ValueError("split must be 'training', 'validation', or 'test'")
        resolved = (
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self._device = torch.device(resolved)
        self._dataset = InMemoryNativeFundusDataset(raw_root)
        checkpoint = torch.load(
            self.run_directory / "best.pt", map_location="cpu", weights_only=False,
        )
        checkpoint_names = tuple(checkpoint["configuration"]["class_names"])
        if checkpoint_names != self._dataset.class_names:
            raise ValueError(
                f"checkpoint/data classes differ: {checkpoint_names} != "
                f"{self._dataset.class_names}"
            )
        self.class_names = checkpoint_names
        self._model = FundusConvNeXtUNet(len(self.class_names), pretrained=False)
        self._model.load_state_dict(checkpoint["model"], strict=False)
        self._model.eval().to(self._device)
        wanted = set(self.metadata.get(f"{split}_case_ids", ()))
        indices = [
            index for index, case_id in enumerate(self._dataset.case_ids)
            if case_id in wanted
        ]
        if not indices:
            raise ValueError(f"none of the run's {split} case IDs exist below raw_root")
        probabilities, targets, valid_regions = [], [], []
        for start in range(0, len(indices), batch_size):
            samples = [self._dataset[index] for index in indices[start:start + batch_size]]
            source = torch.from_numpy(
                np.stack([sample["input"] for sample in samples])
            ).to(self._device)
            probabilities.append(torch.sigmoid(self._model(source)).cpu().numpy())
            targets.append(np.stack([sample["target"] for sample in samples]) >= .5)
            valid_regions.append(
                np.stack([
                    sample.get("valid", np.ones((1, *sample["target"].shape[-2:])))
                    for sample in samples
                ]) >= .5
            )
        self._cached_split = split
        self._cached_probabilities = np.concatenate(probabilities)
        self._cached_targets = np.concatenate(targets)
        self._cached_valid = np.concatenate(valid_regions)
        return len(indices)

    def threshold_sweep(
        self, thresholds: Sequence[float] = tuple(np.linspace(.05, .95, 19)),
    ) -> list[dict]:
        """Calculate global hard Dice at many thresholds without more inference."""
        if self._cached_probabilities is None:
            raise RuntimeError("call cache_predictions(raw_root, split='validation') first")
        probability = self._cached_probabilities
        target = self._cached_targets
        valid = self._cached_valid
        rows = []
        for threshold in thresholds:
            prediction = (probability >= float(threshold)) & valid
            truth = target & valid
            axes = (0, 2, 3)
            intersection = np.logical_and(prediction, truth).sum(axis=axes)
            denominator = prediction.sum(axis=axes) + truth.sum(axis=axes)
            dice = np.where(
                denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.,
            )
            rows.append({
                "threshold": float(threshold),
                "dice_per_class": dice.tolist(),
                "dice_by_class": dict(zip(self.class_names, dice.tolist(), strict=True)),
                "mean_dice": float(dice.mean()),
            })
        return rows

    def plot_threshold_sweep(self, rows: Sequence[dict], *, figsize=(12, 6)):
        figure, axis = plt.subplots(figsize=figsize)
        thresholds = [row["threshold"] for row in rows]
        for name in self.class_names:
            axis.plot(
                thresholds, [row["dice_by_class"][name] for row in rows],
                marker=".", label=name,
            )
        axis.plot(
            thresholds, [row["mean_dice"] for row in rows],
            color="black", linewidth=2.5, linestyle="--", label="mean",
        )
        axis.set(
            title=f"{self._cached_split} threshold calibration",
            xlabel="Probability threshold", ylabel="Global hard Dice", ylim=(0, 1),
        )
        axis.grid(alpha=.2); axis.legend(ncol=2)
        figure.tight_layout()
        return figure

    def representative_cases(self, *, score: str = "mean_present_dice") -> dict[str, dict]:
        results = sorted(self._require_case_results(), key=lambda row: row[score])
        return {"worst": results[0], "median": results[len(results) // 2], "best": results[-1]}

    @torch.inference_mode()
    def plot_representative_cases(
        self, *, score: str = "mean_present_dice", threshold: float = .5,
        figsize=(18, 13),
    ):
        selected = self.representative_cases(score=score)
        figure, axes = plt.subplots(3, 4, figsize=figsize)
        for row_index, (quality, result) in enumerate(selected.items()):
            sample = self._dataset[result["index"]]
            source = torch.from_numpy(sample["input"])[None].to(self._device)
            probability = torch.sigmoid(self._model(source))[0].cpu().numpy()
            prediction = probability >= threshold
            image = np.moveaxis(sample["input"], 0, -1)
            truth = sample["target"] >= .5
            truth_color = self._color_mask(truth)
            prediction_color = self._color_mask(prediction)
            axes[row_index, 0].imshow(image); axes[row_index, 0].set_title(f"{quality}: {sample['case_id']}\n{score}={result[score]:.3f}")
            axes[row_index, 1].imshow(truth_color); axes[row_index, 1].set_title("Ground truth")
            axes[row_index, 2].imshow(prediction_color); axes[row_index, 2].set_title("Prediction")
            axes[row_index, 3].imshow(image)
            axes[row_index, 3].imshow(prediction_color, alpha=.55)
            axes[row_index, 3].set_title(f"Prediction overlay\nvessel Dice={result['vessel_dice']:.3f}")
            for axis in axes[row_index]: axis.axis("off")
        figure.tight_layout()
        return figure

    def _color_mask(self, mask: np.ndarray) -> np.ndarray:
        color = np.zeros((*mask.shape[1:], 3), dtype=np.float32)
        count = np.zeros(mask.shape[1:], dtype=np.float32)
        for index, channel in enumerate(mask):
            color[channel] += self.COLORS[index % len(self.COLORS)]
            count[channel] += 1
        return color / np.maximum(count[..., None], 1)

    def _require_case_results(self) -> list[dict]:
        if self.case_results is None:
            raise RuntimeError("call evaluate_test_cases(raw_root) first")
        return self.case_results
