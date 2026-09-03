"""Analysis and qualitative review of independent fundus training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from .datasets import InMemoryNativeFundusDataset
from .models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusHighResolutionToolUnionConvNeXtUNet,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine, FundusNNUNetV2VesselRest,
    FundusNNUNetV2ToolExtent,
)
from .segmentation_inference import SegmentationInferenceEngine


class FundusTrainingRunAnalyzer:
    """Read one run directory and reproduce held-out per-case predictions."""

    COLORS = np.asarray([
        (1.00, .20, .20), (.20, 1.00, .30), (.20, .55, 1.00),
        (1.00, .75, .15), (.85, .25, 1.00),
    ], dtype=np.float32)

    def __init__(self, run_directory: str | Path, checkpoint_name: str = "best.pt") -> None:
        self.run_directory = Path(run_directory).resolve()
        self.checkpoint_name = checkpoint_name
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
        self._predictions: dict[str, object] = {}

    def analyze(
        self, raw_root: str | Path | None = None, *, split: str = "test", device: str = "auto",
        tta: str = "none", object_consistency: bool = True,
        keep_largest_component: bool = False,
        threshold: float | None = None, representative_score: str = "mean_present_dice",
        object_discovery_dilation_px: int = 8,
        qualitative_cases: int = 3, case_ids: Sequence[str] | None = None,
        random_seed: int = 0,
        show: bool = True,
    ) -> dict:
        """Analyze stored metrics and optionally infer only a few qualitative cases.

        ``raw_root=None`` performs no image loading or inference. When images are
        requested, only ``qualitative_cases`` randomly selected IDs (or explicit
        ``case_ids``) are loaded rather than reconstructing the complete split.
        """
        rows = []
        if raw_root is not None and (qualitative_cases > 0 or case_ids):
            rows = self.evaluate_split(
                raw_root, split=split, device=device, tta=tta,
                object_consistency=object_consistency,
                keep_largest_component=keep_largest_component, threshold=threshold,
                object_discovery_dilation_px=object_discovery_dilation_px,
                maximum_cases=qualitative_cases, case_ids=case_ids,
                random_seed=random_seed,
            )
        report = {
            "summary": self.summary(), "cases": rows,
            "learning_curves": self.plot_learning_curves(),
            "final_metrics": self.plot_final_metrics(),
        }
        if rows:
            report["qualitative_cases"] = self.plot_representative_cases(
                score=representative_score,
            )
        if show:
            from IPython.display import display
            display(report["summary"])
            for name in ("learning_curves", "final_metrics", "qualitative_cases"):
                if name not in report:
                    continue
                display(report[name])
        return report

    def analyze_metadata(self, *, show: bool = True) -> dict:
        """Plot every stored single-run result without loading images or a model."""
        report = {
            "summary": self.summary(),
            "final_metrics_table": self.final_metrics(),
            "learning_curves": self.plot_learning_curves(),
            "training_categories": self.plot_category_learning_curves(),
        }
        if self.test is not None and self.test.get("metrics", {}).get("dice_by_class"):
            report["final_test_categories"] = self.plot_final_metrics()
        if show:
            from IPython.display import display
            display(report["summary"])
            display(report["final_metrics_table"])
            for key in ("learning_curves", "training_categories", "final_test_categories"):
                if key in report:
                    display(report[key])
        return report

    def inspect_masks(
        self, raw_root: str | Path, *, split: str = "test", device: str = "auto",
        tta: str = "none", object_consistency: bool = True,
        keep_largest_component: bool = False,
        threshold: float | None = None, case_count: int = 3,
        case_ids: Sequence[str] | None = None, random_seed: int = 0,
        object_discovery_dilation_px: int = 8, show: bool = True,
    ) -> dict:
        """Infer and display masks for only a small requested set of cases."""
        rows = self.evaluate_split(
            raw_root, split=split, device=device, tta=tta,
            object_consistency=object_consistency,
            keep_largest_component=keep_largest_component, threshold=threshold,
            object_discovery_dilation_px=object_discovery_dilation_px,
            maximum_cases=case_count, case_ids=case_ids, random_seed=random_seed,
        )
        figure = self.plot_representative_cases()
        report = {"cases": rows, "masks": figure}
        if show:
            from IPython.display import display
            display(rows)
            display(figure)
        return report

    @torch.inference_mode()
    def evaluate_split(
        self, raw_root: str | Path, *, split: str = "test", device: str = "auto",
        tta: str = "none", object_consistency: bool = True,
        keep_largest_component: bool = False,
        threshold: float | None = None,
        object_discovery_dilation_px: int = 8,
        maximum_cases: int | None = None, case_ids: Sequence[str] | None = None,
        random_seed: int = 0,
    ) -> list[dict]:
        if split not in {"training", "validation", "test", "all"}:
            raise ValueError("split must be training, validation, test, or all")
        recorded = (
            tuple(dict.fromkeys(
                case_id
                for name in ("training", "validation", "test")
                for case_id in self.metadata.get(f"{name}_case_ids", ())
            ))
            if split == "all" else tuple(self.metadata.get(f"{split}_case_ids", ()))
        )
        if not recorded:
            raise ValueError(f"run metadata contains no {split}_case_ids")
        if case_ids is not None:
            unknown = set(case_ids) - set(recorded)
            if unknown:
                raise ValueError(f"case IDs are not in the recorded {split} split: {sorted(unknown)}")
            selected = tuple(dict.fromkeys(case_ids))
        elif maximum_cases is not None and maximum_cases < len(recorded):
            if maximum_cases <= 0:
                return []
            rng = np.random.default_rng(random_seed)
            selected = tuple(rng.choice(recorded, size=maximum_cases, replace=False).tolist())
        else:
            selected = recorded
        self._dataset = InMemoryNativeFundusDataset(raw_root, case_ids=selected)
        checkpoint_path = self.run_directory / self.checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.class_names = tuple(checkpoint["configuration"]["class_names"])
        model = self._build_model(len(self.class_names))
        model.load_state_dict(checkpoint["model"], strict=False)
        calibrated = checkpoint.get("class_thresholds", {})
        resolved_thresholds = (
            float(threshold) if threshold is not None else {
                index: calibrated.get(name, .5)
                for index, name in enumerate(self.class_names)
            }
        )
        # background_softmax's own single softmax already makes each pixel's
        # raw class exclusive, but neighboring pixels within one physical
        # object can still disagree at the margins -- object consistency's
        # dilate/connected-component/majority-class unification is still
        # meaningful there, so it stays tied to the requested flag regardless
        # of loss profile. background_softmax only changes the activation
        # used to decode probabilities below.
        background_softmax = self.metadata.get("loss_profile") == "background_softmax"
        tool_indices = tuple(
            self.class_names.index(name) for name in ("forceps", "endoilluminator", "cannula")
            if name in self.class_names
        )
        # Tiled sliding-window inference only matches training for runs
        # actually trained on random crops (spatial_strategy="sliding", e.g.
        # vessel_ilm). Tools runs are trained spatial_strategy="full" -- the
        # whole native frame in one forward pass, precisely because identity
        # needs global context (the handle looks the same across every tool
        # class) -- so tiling them here at eval time would cut that context
        # apart mid-object and is not what the model was ever trained to see.
        # Mirrors specialist_pair_analysis.py's identical fundus check.
        roi_size = (512, 512) if self.metadata.get("spatial_strategy") == "sliding" else None
        engine = SegmentationInferenceEngine(
            model, device=device, roi_size=roi_size, overlap=.5,
            window_batch_size=4, tta=tta, thresholds=resolved_thresholds,
            exclusive_class_indices=tool_indices,
            object_discovery_dilation_px=object_discovery_dilation_px,
            activation="background_reference_softmax" if background_softmax else "sigmoid",
        )
        self._model, self._device = model, engine.device
        wanted = set(selected)
        indices = [i for i, case_id in enumerate(self._dataset.case_ids) if case_id in wanted]
        if not indices:
            raise ValueError(f"none of the run's {split} cases exist below raw_root")
        rows, self._predictions = [], {}
        for index in indices:
            sample = self._dataset[index]
            prediction = engine.predict(
                sample["input"], object_consistency=object_consistency,
                keep_largest_component=keep_largest_component,
            )
            self._predictions[sample["case_id"]] = prediction
            dataset_names = tuple(self._dataset.class_names)
            target = np.stack([
                sample["target"][dataset_names.index(name)]
                for name in self.class_names
            ]) >= .5
            intersection = np.logical_and(prediction.mask, target).sum(axis=(1, 2))
            denominator = prediction.mask.sum(axis=(1, 2)) + target.sum(axis=(1, 2))
            dice = np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.)
            present = target.sum(axis=(1, 2)) > 0
            vessel_dice = (
                float(dice[self.class_names.index("vessels")])
                if "vessels" in self.class_names else None
            )
            rows.append({
                "case_id": sample["case_id"], "index": index,
                "dice_by_class": dict(zip(self.class_names, dice.tolist(), strict=True)),
                "mean_dice": float(dice.mean()),
                "mean_present_dice": float(dice[present].mean()) if present.any() else float(dice.mean()),
                "vessel_dice": vessel_dice,
                "tta": tta, "object_consistency": prediction.object_consistency,
                "keep_largest_component": prediction.keep_largest_component,
                "inference_mode": "sliding_window_512" if roi_size is not None else "full_frame",
            })
        self.case_results = sorted(rows, key=lambda row: row["case_id"])
        return self.case_results

    def _read_json(self, name: str) -> dict:
        path = self.run_directory / name
        if not path.is_file():
            raise FileNotFoundError(f"missing training run file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _build_model(self, classes: int):
        model_class = {
            "standard": FundusConvNeXtUNet,
            "high_resolution": FundusHighResolutionConvNeXtUNet,
            "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
            "high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
            "fsg_net": FSGNet,
            "nnunet_v2_faithful": FundusNNUNetV2,
            "nnunet_modern": FundusNNUNetV2,
            "nnunet_modern_vessel_rest": FundusNNUNetV2VesselRest,
            "nnunet_modern_class_refine": FundusNNUNetV2ClassRefine,
            "nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
        }.get(self.metadata.get("model_variant", "standard"), FundusConvNeXtUNet)
        arguments = {"pretrained": False}
        if self.metadata.get("model_variant") in (
            "high_resolution_tool_extent", "nnunet_v2_tool_extent",
        ):
            arguments["tool_indices"] = tuple(
                index for index, name in enumerate(self.class_names)
                if name in {"forceps", "endoilluminator", "cannula"}
            )
        return model_class(classes, **arguments)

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

    def final_metrics(self) -> dict[str, float]:
        """Flatten the already-recorded held-out metrics without inference."""
        metrics = {} if self.test is None else self.test.get("metrics", {})
        result = {
            "selection_score": metrics.get("selection_score"),
            "mean_dice": metrics.get("mean_dice"),
            "hard_mean_dice": metrics.get("hard_mean_dice"),
            "vessel_cldice": metrics.get("vessel_cldice"),
            "tool_mean_dice": metrics.get("tool_mean_dice"),
            "runtime_seconds": metrics.get("runtime_seconds"),
        }
        for name, value in metrics.get("dice_by_class", {}).items():
            result[f"soft_dice/{name}"] = value
        for name, value in metrics.get("hard_dice_by_class", {}).items():
            result[f"hard_dice/{name}"] = value
        return {name: value for name, value in result.items() if value is not None}

    def plot_final_metrics(self, *, hard: bool = True, figsize=(11, 5)):
        """Plot stored test Dice by class; this never loads the dataset."""
        metrics = {} if self.test is None else self.test.get("metrics", {})
        key = "hard_dice_by_class" if hard else "dice_by_class"
        values = metrics.get(key) or metrics.get("dice_by_class", {})
        if not values:
            raise ValueError("run contains no stored per-class test Dice")
        figure, axis = plt.subplots(figsize=figsize)
        names, scores = tuple(values), tuple(values.values())
        bars = axis.bar(names, scores)
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set(title=f"Stored test {'hard' if hard else 'soft'} Dice", ylabel="Dice", ylim=(0, 1))
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        return figure

    def plot_learning_curves(self, *, figsize=(15, 10)):
        if not self.history:
            raise ValueError("run has no epoch history")
        epochs = np.asarray([row["epoch"] for row in self.history])
        figure, axes = plt.subplots(2, 2, figsize=figsize)
        axes[0, 0].plot(epochs, [row["train"]["loss"] for row in self.history], label="train")
        axes[0, 1].plot(epochs, [row["train"]["mean_dice"] for row in self.history], label="train")
        validation_rows = [(row["epoch"], row["validation"]) for row in self.history if "validation" in row]
        if validation_rows:
            validation_epochs = [epoch for epoch, _ in validation_rows]
            axes[0, 0].plot(validation_epochs, [row["loss"] for _, row in validation_rows], label="validation")
            axes[0, 1].plot(validation_epochs, [row["mean_dice"] for _, row in validation_rows], label="validation")
            for name in self.class_names:
                axes[1, 0].plot(
                    validation_epochs,
                    [row.get("dice_by_class", {}).get(name, np.nan) for _, row in validation_rows],
                    label=name,
                )
            scores = [row.get("selection_score", np.nan) for _, row in validation_rows]
            axes[1, 1].plot(validation_epochs, scores)
            finite = np.flatnonzero(np.isfinite(scores))
            if len(finite):
                best = finite[np.argmax(np.asarray(scores)[finite])]
                axes[1, 1].scatter(validation_epochs[best], scores[best], color="red", label="best")
                axes[1, 1].legend()
        else:
            for axis in axes[1]:
                axis.text(.5, .5, "Not recorded\n(all-data training)", ha="center", va="center", transform=axis.transAxes)
        axes[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss"); axes[0, 0].legend()
        axes[0, 1].set(title="Mean Dice", xlabel="Epoch", ylabel="Dice", ylim=(0, 1)); axes[0, 1].legend()
        axes[1, 0].set(title="Validation Dice by class", xlabel="Epoch", ylabel="Dice", ylim=(0, 1))
        if validation_rows: axes[1, 0].legend(fontsize=8, ncol=2)
        axes[1, 1].set(title="Checkpoint-selection score", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
        figure.suptitle(self.run_directory.name)
        figure.tight_layout()
        return figure

    def plot_category_learning_curves(self, *, figsize=(15, 6)):
        """Show stored train/validation per-class Dice across epochs."""
        if not self.history:
            raise ValueError("run has no epoch history")
        epochs = np.asarray([row["epoch"] for row in self.history])
        figure, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
        for axis, split in zip(axes, ("train", "validation"), strict=True):
            for name in self.class_names:
                axis.plot(
                    epochs,
                    [row.get(split, {}).get("dice_by_class", {}).get(name, np.nan)
                     for row in self.history],
                    label=name,
                )
            axis.set(title=f"{split.title()} soft Dice by class", xlabel="Epoch", ylim=(0, 1))
            if split == "validation" and not any("validation" in row for row in self.history):
                axis.text(.5, .5, "Not recorded\n(all-data training)", ha="center", va="center", transform=axis.transAxes)
            else:
                axis.legend(fontsize=8, ncol=2)
            axis.grid(alpha=.2)
        axes[0].set_ylabel("Dice")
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
        self._model = self._build_model(len(self.class_names))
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
        self._model = self._build_model(len(self.class_names))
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
        figsize=None,
    ):
        results = self._require_case_results()
        if len(results) == 3:
            selected = self.representative_cases(score=score)
        else:
            selected = {f"sample {index + 1}": row for index, row in enumerate(results)}
        stored_predictions = {
            quality: self._predictions.get(self._dataset[result["index"]]["case_id"])
            for quality, result in selected.items()
        }
        show_before_after = any(
            stored is not None and (stored.object_consistency or stored.keep_largest_component)
            for stored in stored_predictions.values()
        )
        show_tool_consistency = any(
            stored is not None and stored.tool_diagnostics is not None
            for stored in stored_predictions.values()
        )
        columns = 4 + int(show_before_after) + int(show_tool_consistency)
        figsize = figsize or (4.5 * columns, 4.2 * len(selected))
        figure, axes = plt.subplots(len(selected), columns, figsize=figsize, squeeze=False)
        for row_index, (quality, result) in enumerate(selected.items()):
            sample = self._dataset[result["index"]]
            stored = stored_predictions[quality]
            if stored is None:
                source = torch.from_numpy(sample["input"])[None].to(self._device)
                probability = torch.sigmoid(self._model(source))[0].cpu().numpy()
                prediction = probability >= threshold
                raw_prediction = prediction
            else:
                probability = stored.probability
                prediction = stored.mask
                raw_prediction = stored.raw_mask
            image = np.moveaxis(sample["input"], 0, -1)
            dataset_names = tuple(self._dataset.class_names)
            truth = np.stack([
                sample["target"][dataset_names.index(name)]
                for name in self.class_names
            ]) >= .5
            truth_color = self._color_mask(truth)
            prediction_color = self._color_mask(prediction)
            column = 0
            axes[row_index, column].imshow(image)
            axes[row_index, column].set_title(f"{quality}: {sample['case_id']}\n{score}={result[score]:.3f}")
            column += 1
            axes[row_index, column].imshow(truth_color); axes[row_index, column].set_title("Ground truth")
            column += 1
            if show_before_after:
                axes[row_index, column].imshow(self._color_mask(raw_prediction))
                axes[row_index, column].set_title("Prediction\n(before postprocessing)")
                column += 1
            axes[row_index, column].imshow(prediction_color)
            axes[row_index, column].set_title(
                "Prediction\n(after postprocessing)" if show_before_after else "Prediction"
            )
            column += 1
            axes[row_index, column].imshow(image)
            axes[row_index, column].imshow(prediction_color, alpha=.55)
            detail = (
                f"vessel Dice={result['vessel_dice']:.3f}"
                if result.get("vessel_dice") is not None
                else f"mean present Dice={result['mean_present_dice']:.3f}"
            )
            axes[row_index, column].set_title(f"Prediction overlay\n{detail}")
            column += 1
            if show_tool_consistency:
                if stored is not None and stored.tool_diagnostics is not None:
                    axes[row_index, column].imshow(image, alpha=.5)
                    axes[row_index, column].imshow(self._tool_consistency_panel(stored.tool_diagnostics), alpha=.75)
                    axes[row_index, column].set_title(
                        "Undilated tool mask\nkept (green) vs discarded (red)"
                    )
                else:
                    axes[row_index, column].text(
                        .5, .5, "No tool-consistency\ndiagnostics for this case",
                        ha="center", va="center", transform=axes[row_index, column].transAxes,
                    )
                column += 1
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

    @staticmethod
    def _tool_consistency_panel(diagnostics) -> np.ndarray:
        """RGBA overlay: undilated tool pixels colored by kept/discarded.

        The kept/discarded split comes from the largest-component decision,
        which used dilated components whenever object consistency ran, but
        the drawn extent is always ``diagnostics.undilated_mask`` -- dilation
        never enlarges the geometry shown here.
        """
        kept = diagnostics.kept_mask.any(axis=0)
        discarded = diagnostics.discarded_mask.any(axis=0)
        panel = np.zeros((*kept.shape, 4), dtype=np.float32)
        panel[kept] = (.20, 1.00, .30, 1.0)
        panel[discarded] = (1.00, .20, .20, 1.0)
        return panel

    def _require_case_results(self) -> list[dict]:
        if self.case_results is None:
            raise RuntimeError("call evaluate_test_cases(raw_root) first")
        return self.case_results
