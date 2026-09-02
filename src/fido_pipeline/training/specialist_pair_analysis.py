"""Joint analysis for vessel and tools/ILM specialist segmentation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Mapping, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .datasets import (
    InMemoryNativeFundusDataset, InMemoryNativeOCTProjectionDataset,
    oct_projection_preset,
)
from .models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusHighResolutionToolUnionConvNeXtUNet, FundusNNUNetV2,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    OCTEnfaceConvNeXtUNet,
)
from .segmentation_inference import SegmentationInferenceEngine


class SpecialistTrainingPairAnalyzer:
    """Combine independently trained vessel and tools/ILM checkpoints."""

    CANONICAL_CLASSES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")
    COLORS = np.asarray([
        (1.00, .20, .20), (.20, 1.00, .30), (.20, .55, 1.00),
        (1.00, .75, .15), (.85, .25, 1.00),
    ], np.float32)

    def __init__(
        self, vessel_run: str | Path, tools_run: str | Path, *,
        modality: Literal["fundus", "oct"],
        vessel_checkpoint: str = "best.pt", tools_checkpoint: str = "best.pt",
    ) -> None:
        self.modality = modality
        self.vessel_run = Path(vessel_run).resolve()
        self.tools_run = Path(tools_run).resolve()
        self.vessel_checkpoint = vessel_checkpoint
        self.tools_checkpoint = tools_checkpoint
        self.vessel_metadata = self._metadata(self.vessel_run)
        self.tools_metadata = self._metadata(self.tools_run)
        self._validate_pair()
        available = set(self.vessel_metadata.get("class_names", ())) | set(
            self.tools_metadata.get("class_names", ())
        )
        self.class_names = tuple(
            name for name in self.CANONICAL_CLASSES if name in available
        )

    def show_training_overview(self, *, show: bool = True) -> dict:
        """Show stored learning curves and test metrics without rerunning inference."""
        analyzer_type = self._analyzer_type()
        analyzers = {
            "vessels": analyzer_type(self.vessel_run),
            "tools_ilm": analyzer_type(self.tools_run),
        }
        summaries = {name: analyzer.summary() for name, analyzer in analyzers.items()}
        metrics = {name: self._stored_metrics(analyzer) for name, analyzer in analyzers.items()}
        curves = self._plot_pair_curves(analyzers)
        comparison = self._plot_stored_metrics(metrics)
        report = {
            "summaries": summaries, "stored_test_metrics": metrics,
            "learning_curves": curves, "stored_test_comparison": comparison,
        }
        if show:
            from IPython.display import display
            display(summaries)
            display(metrics)
            display(curves)
            display(comparison)
        return report

    @torch.inference_mode()
    def inspect_masks(
        self, raw_root: str | Path, mask_cache: str | Path, *,
        split: Literal["training", "validation", "test", "all"] = "test",
        case_count: int = 4, case_ids: Sequence[str] | None = None,
        random_seed: int = 0, device: str = "auto", tta: str = "none",
        use_calibrated_thresholds: bool = True, object_consistency: bool = True,
        object_discovery_dilation_px: int = 8, display_channel: int = 0,
        show_probabilities: bool = False, show: bool = True,
    ) -> dict:
        """Infer both specialists and display their merged semantic masks.

        Explicit ``case_ids`` may come from any stored split. ``split`` is used
        only as the sampling pool when case IDs are not supplied.
        """
        selected = self._select_cases(split, case_count, case_ids, random_seed)
        dataset = self._dataset(raw_root, mask_cache, selected)
        vessel_checkpoint, vessel_engine = self._engine(
            self.vessel_run, self.vessel_metadata, device, tta,
            use_calibrated_thresholds, object_consistency=False,
            object_discovery_dilation_px=object_discovery_dilation_px,
            checkpoint_name=self.vessel_checkpoint,
        )
        tools_checkpoint, tools_engine = self._engine(
            self.tools_run, self.tools_metadata, device, tta,
            use_calibrated_thresholds, object_consistency=object_consistency,
            object_discovery_dilation_px=object_discovery_dilation_px,
            checkpoint_name=self.tools_checkpoint,
        )
        rows, panels = [], []
        for index in range(len(dataset)):
            sample = dataset[index]
            source, target = self._prepare_sample(
                sample, tuple(dataset.class_names), vessel_checkpoint, tools_checkpoint,
            )
            vessel_prediction = vessel_engine.predict(source, object_consistency=False)
            tools_prediction = tools_engine.predict(
                source, object_consistency=object_consistency,
            )
            probability = self._merge_channels(
                vessel_prediction.probability,
                tuple(vessel_checkpoint["configuration"]["class_names"]),
                tools_prediction.probability,
                tuple(tools_checkpoint["configuration"]["class_names"]),
            )
            mask = self._merge_channels(
                vessel_prediction.mask,
                tuple(vessel_checkpoint["configuration"]["class_names"]),
                tools_prediction.mask,
                tuple(tools_checkpoint["configuration"]["class_names"]),
                dtype=bool,
            )
            intersection = np.logical_and(mask, target).sum(axis=(1, 2))
            denominator = mask.sum(axis=(1, 2)) + target.sum(axis=(1, 2))
            dice = np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.)
            present = target.sum(axis=(1, 2)) > 0
            row = {
                "case_id": sample["case_id"],
                "mean_dice": float(dice.mean()),
                "mean_present_dice": float(dice[present].mean()) if present.any() else float(dice.mean()),
                "dice_by_class": dict(zip(self.class_names, dice.tolist(), strict=True)),
            }
            rows.append(row)
            panels.append((sample, source, target, probability, mask, row))
        figure = self._plot_masks(
            panels, display_channel=display_channel,
            show_probabilities=show_probabilities,
        )
        report = {"cases": rows, "masks": figure}
        if show:
            from IPython.display import display
            display(rows)
            display(figure)
        return report

    def _validate_pair(self) -> None:
        vessel_classes = tuple(self.vessel_metadata.get("class_names", ()))
        tool_classes = tuple(self.tools_metadata.get("class_names", ()))
        if vessel_classes != ("vessels",):
            raise ValueError(f"vessel run must predict only vessels, got {vessel_classes}")
        allowed_tools = set(self.CANONICAL_CLASSES[1:])
        if "ilm" not in tool_classes or not set(tool_classes).issubset(allowed_tools):
            raise ValueError(
                f"tools run must predict ILM and only recognized tool classes, got {tool_classes}"
            )
        if self.modality == "fundus" and set(tool_classes) != allowed_tools:
            raise ValueError(
                f"fundus tools run must predict all fundus tool classes, got {tool_classes}"
            )
        for split in ("training", "validation", "test"):
            left = tuple(self.vessel_metadata.get(f"{split}_case_ids", ()))
            right = tuple(self.tools_metadata.get(f"{split}_case_ids", ()))
            if left != right:
                raise ValueError(f"specialist runs use different {split} splits")

    def _select_cases(self, split, count, case_ids, seed):
        if case_ids is not None:
            all_cases = set().union(*(
                set(self.vessel_metadata.get(f"{name}_case_ids", ()))
                for name in ("training", "validation", "test")
            ))
            unknown = set(case_ids) - all_cases
            if unknown:
                raise ValueError(f"unknown run case IDs: {sorted(unknown)}")
            if not case_ids:
                raise ValueError("case_ids cannot be empty")
            return tuple(dict.fromkeys(case_ids))
        available = (
            tuple(dict.fromkeys(
                case_id
                for name in ("training", "validation", "test")
                for case_id in self.vessel_metadata.get(f"{name}_case_ids", ())
            ))
            if split == "all" else
            tuple(self.vessel_metadata.get(f"{split}_case_ids", ()))
        )
        if not available:
            raise ValueError(f"run contains no {split} cases")
        count = min(max(int(count), 1), len(available))
        return tuple(np.random.default_rng(seed).choice(available, count, replace=False).tolist())

    def _dataset(self, raw_root, mask_cache, selected):
        if self.modality == "fundus":
            return InMemoryNativeFundusDataset(
                raw_root, semantic_mask_cache=mask_cache, case_ids=selected,
            )
        preset = self.vessel_metadata.get("projection_preset", "mean_std_max")
        if preset != self.tools_metadata.get("projection_preset", preset):
            raise ValueError("OCT specialist projection presets differ")
        return InMemoryNativeOCTProjectionDataset(
            raw_root, semantic_mask_cache=mask_cache, case_ids=selected,
            projection_specs=oct_projection_preset(preset),
        )

    def _prepare_sample(
        self, sample, dataset_class_names, vessel_checkpoint, tools_checkpoint,
    ):
        source = torch.as_tensor(sample["input"]).float()
        target = torch.as_tensor(sample["target"]).float()
        if self.modality == "oct":
            vessel_shape = tuple(vessel_checkpoint["configuration"].get("input_shape", (512, 512)))
            tools_shape = tuple(tools_checkpoint["configuration"].get("input_shape", vessel_shape))
            if vessel_shape != tools_shape:
                raise ValueError("OCT specialist input shapes differ")
            source = F.interpolate(source[None], size=vessel_shape, mode="bilinear", align_corners=False)[0]
            target = F.interpolate(target[None], size=vessel_shape, mode="nearest")[0]
        target = target.numpy() >= .5
        aligned = np.zeros((len(self.class_names), *target.shape[-2:]), dtype=bool)
        for index, name in enumerate(dataset_class_names):
            if name in self.class_names:
                aligned[self.class_names.index(name)] = target[index]
        return source, aligned

    def _engine(
        self, run, metadata, device, tta, calibrated, object_consistency,
        object_discovery_dilation_px, checkpoint_name,
    ):
        checkpoint_path = run / checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        names = tuple(checkpoint["configuration"]["class_names"])
        model = self._build_model(metadata, names)
        model.load_state_dict(checkpoint["model"], strict=False)
        stored_thresholds = checkpoint.get("class_thresholds", {})
        thresholds_path = run / "thresholds.json"
        if calibrated and not stored_thresholds and thresholds_path.is_file():
            stored_thresholds = json.loads(thresholds_path.read_text()).get(
                "threshold_by_class", {}
            )
        thresholds = {
            index: stored_thresholds.get(name, .5) if calibrated else .5
            for index, name in enumerate(names)
        }
        exclusive = tuple(
            index for index, name in enumerate(names)
            if name in {"forceps", "endoilluminator", "cannula"}
        ) if object_consistency else ()
        roi_size = None
        if self.modality == "fundus" and metadata.get("spatial_strategy") == "sliding":
            roi_size = (512, 512)
        engine = SegmentationInferenceEngine(
            model, device=device, roi_size=roi_size, overlap=.5,
            window_batch_size=4, tta=tta, thresholds=thresholds,
            exclusive_class_indices=exclusive,
            object_discovery_dilation_px=object_discovery_dilation_px,
        )
        return checkpoint, engine

    def _build_model(self, metadata, class_names):
        variant = (
            metadata.get("model_variant", "standard") if self.modality == "fundus"
            else metadata.get("enface_model_variant", "standard")
        )
        model_class = {
            "standard": FundusConvNeXtUNet if self.modality == "fundus" else OCTEnfaceConvNeXtUNet,
            "high_resolution": FundusHighResolutionConvNeXtUNet,
            "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
            "high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
            "fsg_net": FSGNet,
            "nnunet_modern": FundusNNUNetV2,
            "nnunet_v2": FundusNNUNetV2,
        }.get(variant)
        if model_class is None:
            raise ValueError(f"unsupported specialist model variant: {variant}")
        arguments = {"pretrained": False}
        if variant == "high_resolution_tool_extent":
            arguments["tool_indices"] = tuple(
                index for index, name in enumerate(class_names)
                if name in {"forceps", "endoilluminator", "cannula"}
            )
        return model_class(len(class_names), **arguments)

    def _merge_channels(self, vessels, vessel_names, tools, tool_names, dtype=np.float32):
        shape = vessels.shape[-2:]
        result = np.zeros((len(self.class_names), *shape), dtype=dtype)
        for values, names in ((vessels, vessel_names), (tools, tool_names)):
            if values.shape[-2:] != shape:
                values = np.stack([
                    cv2.resize(channel.astype(np.float32), shape[::-1], interpolation=cv2.INTER_NEAREST)
                    for channel in values
                ]).astype(values.dtype)
            for index, name in enumerate(names):
                result[self.class_names.index(name)] = values[index]
        return result

    def _plot_masks(self, panels, *, display_channel, show_probabilities):
        columns = 6 if show_probabilities else 5
        figure, axes = plt.subplots(len(panels), columns, figsize=(4 * columns, 4 * len(panels)), squeeze=False)
        for row_index, (sample, source, target, probability, mask, row) in enumerate(panels):
            image = np.moveaxis(source.numpy(), 0, -1)
            if self.modality == "oct":
                image = image[..., min(display_channel, image.shape[-1] - 1)]
            displays = [
                (image, "Input", "gray" if image.ndim == 2 else None),
                (self._color_mask(target), "Ground truth", None),
                (self._color_mask(mask), "Combined prediction", None),
                (self._overlay(image, target), "GT overlay", None),
                (self._overlay(image, mask), "Prediction overlay", None),
            ]
            if show_probabilities:
                displays.append((probability[0], "Vessel probability", "magma"))
            for column, (value, title, cmap) in enumerate(displays):
                axes[row_index, column].imshow(value, cmap=cmap)
                prefix = (
                    f"{sample['case_id']} | mean={row['mean_present_dice']:.3f}\n"
                    if column == 0 else ""
                )
                axes[row_index, column].set_title(prefix + title)
                axes[row_index, column].axis("off")
        figure.tight_layout()
        return figure

    def _color_mask(self, mask):
        result = np.zeros((*mask.shape[-2:], 3), np.float32)
        for index, color in enumerate(self.COLORS[:len(self.class_names)]):
            result[mask[index]] = color
        return result

    def _overlay(self, image, mask):
        base = np.asarray(image, np.float32)
        if base.ndim == 2:
            base = np.repeat(base[..., None], 3, axis=-1)
        base = np.clip(base, 0, 1)
        color = self._color_mask(mask)
        active = mask.any(axis=0)[..., None]
        return np.where(active, .45 * base + .55 * color, base)

    def _plot_pair_curves(self, analyzers):
        figure, axes = plt.subplots(2, 2, figsize=(16, 10))
        for column, (name, analyzer) in enumerate(analyzers.items()):
            epochs = [row["epoch"] for row in analyzer.history]
            axes[0, column].plot(epochs, [row["train"]["loss"] for row in analyzer.history], label="train")
            axes[0, column].plot(epochs, [row["validation"]["loss"] for row in analyzer.history], label="validation")
            axes[0, column].set(title=f"{name}: loss", xlabel="Epoch"); axes[0, column].legend()
            for class_name in analyzer.class_names:
                axes[1, column].plot(
                    epochs,
                    [row["validation"].get("dice_by_class", {}).get(class_name, np.nan) for row in analyzer.history],
                    label=class_name,
                )
            axes[1, column].set(title=f"{name}: validation Dice", xlabel="Epoch", ylim=(0, 1))
            axes[1, column].legend(fontsize=8)
        figure.tight_layout(); return figure

    @staticmethod
    def _stored_metrics(analyzer):
        metrics = {} if analyzer.test is None else analyzer.test.get("metrics", {})
        return {
            "mean_dice": metrics.get("mean_dice"),
            "hard_mean_dice": metrics.get("hard_mean_dice"),
            "dice_by_class": metrics.get("dice_by_class", {}),
            "hard_dice_by_class": metrics.get("hard_dice_by_class", {}),
        }

    def _plot_stored_metrics(self, metrics):
        names, values, groups = [], [], []
        for group, item in metrics.items():
            scores = item.get("hard_dice_by_class") or item.get("dice_by_class", {})
            for name, value in scores.items():
                names.append(name); values.append(value); groups.append(group)
        figure, axis = plt.subplots(figsize=(12, 5))
        bars = axis.bar(range(len(values)), values, color=["tab:red" if g == "vessels" else "tab:blue" for g in groups])
        axis.set_xticks(range(len(names)), names, rotation=25)
        axis.set_ylim(0, 1); axis.set_ylabel("Dice"); axis.set_title("Stored held-out specialist performance")
        axis.bar_label(bars, fmt="%.3f", padding=2)
        figure.tight_layout(); return figure

    def _analyzer_type(self):
        if self.modality == "fundus":
            from .run_analysis import FundusTrainingRunAnalyzer
            return FundusTrainingRunAnalyzer
        from .oct_run_analysis import OCTTrainingRunAnalyzer
        return OCTTrainingRunAnalyzer

    @staticmethod
    def _metadata(run):
        path = run / "run.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing specialist run metadata: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
