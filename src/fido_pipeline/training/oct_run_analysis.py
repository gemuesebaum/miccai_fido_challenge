"""Backward-compatible analysis of native OCT en-face training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .augmentation import apply_projection_mode
from .datasets import InMemoryNativeOCTProjectionDataset, TargetSubsetDataset, oct_projection_preset
from .models import (
    FundusHighResolutionConvNeXtUNet, FundusHighResolutionToolUnionConvNeXtUNet,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    FundusNNUNetV2, FundusNNUNetV2ToolExtent,
    OCTEnfaceConvNeXtUNet,
)
from .segmentation_inference import SegmentationInferenceEngine


class OCTTrainingRunAnalyzer:
    """Load old or current OCT checkpoints and reproduce recorded splits."""

    COLORS = np.asarray([
        (1.00, .20, .20), (.20, 1.00, .30), (.20, .55, 1.00),
        (1.00, .75, .15), (.85, .25, 1.00), (.15, 1.00, 1.00),
    ], dtype=np.float32)

    def __init__(self, run_directory: str | Path, checkpoint_name: str = "best.pt") -> None:
        self.run_directory = Path(run_directory).resolve()
        self.checkpoint_name = checkpoint_name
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
        object_consistency: bool = True, keep_largest_component: bool = False,
        object_discovery_dilation_px: int = 8,
        show: bool = True,
    ) -> dict:
        rows = self.evaluate_split(
            raw_root, split=split, device=device, threshold=threshold,
            input_mode=input_mode, tta=tta,
            exclusive_class_indices=exclusive_class_indices,
            object_consistency=object_consistency,
            keep_largest_component=keep_largest_component,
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

    def analyze_metadata(self, *, show: bool = True) -> dict:
        """Show stored training and test results without rerunning inference."""
        report = {
            "summary": self.summary(),
            "learning_curves": self.plot_learning_curves(),
        }
        if self.test is not None and self.test.get("metrics", {}).get("dice_by_class"):
            report["stored_test_metrics"] = self.plot_final_metrics()
        if show:
            from IPython.display import display
            display(report["summary"])
            display(report["learning_curves"])
            if "stored_test_metrics" in report:
                display(report["stored_test_metrics"])
        return report

    def plot_final_metrics(self, *, hard: bool = True, figsize=(11, 5)):
        metrics = {} if self.test is None else self.test.get("metrics", {})
        key = "hard_dice_by_class" if hard else "dice_by_class"
        values = metrics.get(key) or metrics.get("dice_by_class", {})
        if not values:
            raise ValueError("run contains no stored per-class test Dice")
        figure, axis = plt.subplots(figsize=figsize)
        names, scores = tuple(values), tuple(values.values())
        bars = axis.bar(names, scores)
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set(
            title=f"Stored test {'hard' if hard else 'soft'} Dice",
            ylabel="Dice", ylim=(0, 1),
        )
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        return figure

    def _checkpoint_metadata(self) -> dict:
        path = self.run_directory / self.checkpoint_name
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
        available_splits = tuple(
            split for split in ("train", "validation")
            if any(split in row for row in self.history)
        )
        for split in available_splits:
            axes[0, 0].plot(
                epochs, [row[split]["loss"] for row in self.history],
                "-", label=split,
            )
            axes[0, 1].plot(
                epochs, [row[split]["mean_dice"] for row in self.history],
                "-", label=split,
            )
        if all("validation_ema" in row for row in self.history):
            axes[0, 1].plot(
                epochs, [row["validation_ema"]["mean_dice"] for row in self.history],
                "--", label="validation EMA",
            )
        axes[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
        axes[0, 1].set(title="Mean soft Dice", xlabel="Epoch", ylabel="Dice", ylim=(0, 1))
        axes[0, 0].legend(); axes[0, 1].legend()
        validation_rows = [(row["epoch"], row["validation"]) for row in self.history if "validation" in row]
        validation_epochs = [epoch for epoch, _ in validation_rows]
        for name in self.class_names:
            axes[1, 0].plot(validation_epochs, [
                row.get("dice_by_class", {}).get(name, np.nan) for _, row in validation_rows
            ], label=name)
        axes[1, 0].set(
            title="Validation Dice by native OCT label", xlabel="Epoch",
            ylabel="Dice", ylim=(0, 1),
        )
        if validation_rows:
            axes[1, 0].legend(fontsize=8, ncol=2)
        else:
            for axis in axes[1]:
                axis.text(.5, .5, "Not recorded\n(all-data training)", ha="center", va="center", transform=axis.transAxes)
        scores = [row.get("selection_score", np.nan) for _, row in validation_rows]
        axes[1, 1].plot(validation_epochs, scores, label="standard")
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
        object_consistency: bool = True, keep_largest_component: bool = False,
        object_discovery_dilation_px: int = 8,
        maximum_cases: int | None = None,
        case_ids: Sequence[str] | None = None,
        random_seed: int = 0,
        scenario: str | None = None,
    ) -> list[dict]:
        if split not in {"training", "validation", "test", "all"}:
            raise ValueError("split must be training, validation, test, or all")
        checkpoint_path = self.run_directory / self.checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        configuration = checkpoint.get("configuration", {})
        checkpoint_names = tuple(configuration.get("class_names", self.class_names))
        if not checkpoint_names:
            raise ValueError("checkpoint does not identify its output classes")
        self.class_names = checkpoint_names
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
        eligible = tuple(
            case_id for case_id in recorded
            if scenario is None or case_id.lower().startswith(scenario.lower() + "_")
        )
        if not eligible:
            raise ValueError(f"run contains no {split} cases for scenario={scenario!r}")
        if case_ids is not None:
            unknown = set(case_ids) - set(eligible)
            if unknown:
                raise ValueError(f"case IDs are outside the requested run subset: {sorted(unknown)}")
            wanted = tuple(dict.fromkeys(case_ids))
        elif maximum_cases is not None and maximum_cases < len(eligible):
            if maximum_cases <= 0:
                return []
            wanted = tuple(np.random.default_rng(random_seed).choice(
                eligible, size=maximum_cases, replace=False,
            ).tolist())
        else:
            wanted = eligible
        label_ids = self.metadata.get("native_label_ids")
        semantic_mask_cache = None
        if not label_ids:
            if self.metadata.get("semantic_mask_cache"):
                # Runs trained against a semantic mask cache (hybrid_specialists_*,
                # hierarchy_redesign_*) use semantic class names ("vessels",
                # "ilm", ...), not native "label_N" IDs -- the recorded cache
                # path is remote-absolute, so re-derive the local equivalent
                # from raw_root's sibling data/processed instead of using it.
                semantic_mask_cache = (
                    Path(raw_root).resolve().parent / "processed"
                    / "semantic_masks_v1" / "oct_masks.npz"
                )
                if not semantic_mask_cache.is_file():
                    raise FileNotFoundError(
                        "run metadata references a semantic mask cache but none was "
                        f"found locally at {semantic_mask_cache}; build it with "
                        "build_and_stream_semantic_mask_cache.sh"
                    )
            else:
                try:
                    label_ids = tuple(int(name.removeprefix("label_")) for name in checkpoint_names)
                except ValueError as error:
                    raise ValueError("native OCT label IDs are missing from run metadata") from error
        self._dataset = InMemoryNativeOCTProjectionDataset(
            raw_root, label_ids=label_ids, semantic_mask_cache=semantic_mask_cache,
            case_ids=wanted, progress=progress,
            projection_specs=oct_projection_preset(
                self.metadata.get("projection_preset", "std_mean_p10")
            ),
        )
        if tuple(self._dataset.class_names) != checkpoint_names:
            # A task-specific checkpoint (e.g. vessel_ilm, tools_no_ilm) only
            # ever sees a subset of the full cache's classes -- subset down
            # to exactly what the checkpoint was trained on, same as
            # TargetSubsetDataset does at training time.
            if semantic_mask_cache is not None and set(checkpoint_names) <= set(self._dataset.class_names):
                self._dataset = TargetSubsetDataset(self._dataset, checkpoint_names)
            else:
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
            "nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
        }.get(self.metadata.get("enface_model_variant", "standard"))
        if model_class is None:
            raise ValueError(
                f"unknown OCT en-face model variant: "
                f"{self.metadata.get('enface_model_variant')}"
            )
        arguments = {"pretrained": False}
        if self.metadata.get("enface_model_variant") in (
            "high_resolution_tool_extent", "nnunet_v2_tool_extent",
        ):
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
        # background_softmax's single softmax already makes each pixel's raw
        # class exclusive, but neighboring pixels within one physical object
        # can still disagree at the margins -- object consistency's
        # dilate/connected-component/majority-class unification is still
        # meaningful there, so it stays tied to the requested flag regardless
        # of loss profile. background_softmax only changes the activation
        # used to decode probabilities below.
        background_softmax = self.metadata.get("loss_profile") == "background_softmax"
        engine = SegmentationInferenceEngine(
            self._model, device=str(self._device), roi_size=None, tta=tta,
            thresholds=threshold_mapping,
            exclusive_class_indices=exclusive_class_indices,
            object_discovery_dilation_px=object_discovery_dilation_px,
            activation="background_reference_softmax" if background_softmax else "sigmoid",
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
                engine.predict(
                    item, object_consistency=bool(exclusive_class_indices) and object_consistency,
                    keep_largest_component=bool(exclusive_class_indices) and keep_largest_component,
                )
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

    def inspect_masks(
        self, raw_root: str | Path, *, split: str = "test", scenario: str | None = None,
        case_count: int = 3, case_ids: Sequence[str] | None = None,
        random_seed: int = 0, device: str = "auto", tta: str = "none",
        threshold: float | Mapping[str, float] | None = None,
        input_mode: str = "all", exclusive_class_indices: tuple[int, ...] = (),
        object_consistency: bool = True, keep_largest_component: bool = False,
        object_discovery_dilation_px: int = 8, show: bool = True,
    ) -> dict:
        rows = self.evaluate_split(
            raw_root, split=split, device=device, threshold=threshold,
            input_mode=input_mode, tta=tta,
            exclusive_class_indices=exclusive_class_indices,
            object_consistency=object_consistency,
            keep_largest_component=keep_largest_component,
            object_discovery_dilation_px=object_discovery_dilation_px,
            maximum_cases=case_count, case_ids=case_ids,
            random_seed=random_seed, scenario=scenario,
        )
        figure = self.plot_representative_cases()
        report = {"cases": rows, "masks": figure}
        if show:
            from IPython.display import display
            display(rows)
            display(figure)
        return report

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
        self, *, score: str = "mean_present_dice", figsize=None,
    ):
        selected = self.representative_cases(score=score)
        stored_predictions = {
            quality: self._prediction_objects.get(self._dataset[row["index"]]["case_id"])
            for quality, row in selected.items()
        }
        show_before_after = any(
            stored is not None and (stored.object_consistency or stored.keep_largest_component)
            for stored in stored_predictions.values()
        )
        show_tool_consistency = any(
            stored is not None and stored.tool_diagnostics is not None
            for stored in stored_predictions.values()
        )
        fixed_columns = 6
        columns = fixed_columns + int(show_before_after) + int(show_tool_consistency)
        figsize = figsize or (20 / fixed_columns * columns, 13)
        figure, axes = plt.subplots(3, columns, figsize=figsize)
        for row_index, (quality, row) in enumerate(selected.items()):
            sample = self._dataset[row["index"]]
            stored = stored_predictions[quality]
            source = torch.from_numpy(sample["input"])[None]
            source = F.interpolate(source, size=(512, 512), mode="bilinear", align_corners=False)[0].numpy()
            target = torch.from_numpy(sample["target"])[None]
            target = F.interpolate(target, size=(512, 512), mode="bilinear", align_corners=False)[0].numpy() >= .5
            probability = torch.from_numpy(self._probabilities[sample["case_id"]])[None]
            probability = F.interpolate(
                probability, size=(512, 512), mode="bilinear", align_corners=False,
            )[0].numpy()
            thresholds = np.asarray(list(row["thresholds"].values()))[:, None, None]
            prediction = probability >= thresholds
            truth_color = self._color_mask(target)
            prediction_color = self._color_mask(prediction)
            # Labelled from the dataset's actual channel names, not a
            # hardcoded std_mean_p10 assumption -- these must stay correct
            # regardless of which projection preset is actually configured.
            projection_names = getattr(self._dataset, "projection_names", None) or (
                f"channel {index}" for index in range(source.shape[0])
            )
            panels = [
                *((source[index], f"{name} projection", "gray")
                  for index, name in enumerate(projection_names)),
                (truth_color, "Native OCT labels", None),
            ]
            if show_before_after:
                if stored is not None:
                    raw_probability = torch.from_numpy(stored.raw_probability)[None]
                    raw_probability = F.interpolate(
                        raw_probability, size=(512, 512), mode="bilinear", align_corners=False,
                    )[0].numpy()
                    raw_prediction = raw_probability >= thresholds
                else:
                    raw_prediction = prediction
                panels.append((
                    self._color_mask(raw_prediction), "Prediction\n(before postprocessing)", None,
                ))
            panels.append((
                prediction_color,
                "Prediction\n(after postprocessing)" if show_before_after else "Prediction",
                None,
            ))
            panels.append((
                probability[0], f"Class 0 probability\nDice={row['primary_class_dice']:.3f}", "magma",
            ))
            for column, (image, title, cmap) in enumerate(panels):
                axes[row_index, column].imshow(image, cmap=cmap)
                prefix = f"{quality}: {sample['case_id']}\n{score}={row[score]:.3f}\n" if column == 0 else ""
                axes[row_index, column].set_title(prefix + title)
                axes[row_index, column].axis("off")
            if show_tool_consistency:
                axis = axes[row_index, fixed_columns + int(show_before_after)]
                if stored is not None and stored.tool_diagnostics is not None:
                    axis.imshow(source[0], cmap="gray", alpha=.5)
                    axis.imshow(
                        self._tool_consistency_panel(stored.tool_diagnostics, size=(512, 512)),
                        alpha=.75,
                    )
                    axis.set_title("Undilated tool mask\nkept (green) vs discarded (red)")
                else:
                    axis.text(
                        .5, .5, "No tool-consistency\ndiagnostics for this case",
                        ha="center", va="center", transform=axis.transAxes,
                    )
                axis.axis("off")
        figure.tight_layout(); return figure

    @staticmethod
    def _tool_consistency_panel(diagnostics, *, size: tuple[int, int]) -> np.ndarray:
        """RGBA overlay: undilated tool pixels colored by kept/discarded.

        The kept/discarded split comes from the largest-component decision,
        which used dilated components whenever object consistency ran, but
        the drawn extent is always ``diagnostics.undilated_mask`` -- dilation
        never enlarges the geometry shown here. Masks are nearest-neighbor
        resized to the display size to keep their hard edges.
        """
        def resize(mask):
            tensor = torch.from_numpy(mask.any(axis=0))[None, None].float()
            return F.interpolate(tensor, size=size, mode="nearest")[0, 0].numpy() > 0

        kept = resize(diagnostics.kept_mask)
        discarded = resize(diagnostics.discarded_mask)
        panel = np.zeros((*size, 4), dtype=np.float32)
        panel[kept] = (.20, 1.00, .30, 1.0)
        panel[discarded] = (1.00, .20, .20, 1.0)
        return panel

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
