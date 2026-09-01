"""GPU evaluation of individual fundus segmenters and probability ensembles."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from .datasets import InMemoryNativeFundusDataset
from .models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine, FundusNNUNetV2VesselRest,
)
from .segmentation_inference import SegmentationInferenceEngine
from .tool_consistency import ToolObjectConsistencyPostprocessor


class FundusEnsembleEvaluator:
    """Compare individual/TTA/ensemble predictions on one common held-out split."""

    TTA_DIMENSIONS = ((), (-1,), (-2,), (-2, -1))

    def __init__(
        self, run_directories: Sequence[str | Path], raw_root: str | Path,
        output: str | Path, *, device: str = "auto", split: str = "test",
        roi_size: tuple[int, int] = (512, 512), object_dilation_px: int = 8,
        tune_object_dilation: bool = True,
    ) -> None:
        if len(run_directories) < 2:
            raise ValueError("at least two run directories are required")
        self.runs = tuple(Path(path).resolve() for path in run_directories)
        self.raw_root = Path(raw_root)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self.split = split
        self.roi_size = roi_size
        self.object_dilation_px = int(object_dilation_px)
        self.tune_object_dilation = bool(tune_object_dilation)

    @torch.inference_mode()
    def evaluate(self) -> dict:
        metadata = [self._read_json(path / "run.json") for path in self.runs]
        checkpoints = [
            torch.load(path / "best.pt", map_location="cpu", weights_only=False)
            for path in self.runs
        ]
        class_names = tuple(checkpoints[0]["configuration"]["class_names"])
        if any(tuple(item["configuration"]["class_names"]) != class_names for item in checkpoints):
            raise ValueError("ensemble checkpoints have different class layouts")
        split_key = f"{self.split}_case_ids"
        case_sets = [set(item.get(split_key, ())) for item in metadata]
        if not all(case_sets):
            raise ValueError(f"every run must record non-empty {split_key}")
        case_ids = tuple(sorted(set.intersection(*case_sets)))
        if not case_ids:
            raise ValueError("runs have no common held-out cases")
        dataset = InMemoryNativeFundusDataset(self.raw_root, case_ids=case_ids)
        tool_indices = tuple(
            class_names.index(name)
            for name in ("forceps", "endoilluminator", "cannula")
            if name in class_names
        )
        labels = [path.name for path in self.runs]
        models, engines, thresholds = [], [], []
        for run, info, checkpoint in zip(self.runs, metadata, checkpoints, strict=True):
            model = self._build_model(info, len(class_names))
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval().to(self.device)
            models.append(model)
            engines.append(SegmentationInferenceEngine(
                model, device=str(self.device), roi_size=self.roi_size,
                overlap=.5, window_batch_size=4, tta="none",
            ))
            calibrated = checkpoint.get("class_thresholds", {})
            thresholds.append(np.asarray([
                float(calibrated.get(name, .5)) for name in class_names
            ], dtype=np.float32))
        thresholds = np.stack(thresholds)
        tuning = None
        if tool_indices and self.tune_object_dilation:
            tuning = self._tune_object_dilation(
                metadata, engines, thresholds, class_names, tool_indices,
            )
            self.object_dilation_px = int(tuning["best_radius_px"])
        postprocessor = ToolObjectConsistencyPostprocessor(
            tool_indices, discovery_dilation_radius_px=self.object_dilation_px,
        ) if tool_indices else None

        accumulators: dict[str, dict] = {}
        case_rows: list[dict] = []
        total_started = perf_counter()
        for case_number, sample in enumerate(dataset, start=1):
            source = torch.as_tensor(sample["input"], dtype=torch.float32, device=self.device)[None]
            target = np.asarray(sample["target"] >= .5)
            valid = np.asarray(sample["valid"] >= .5)
            member_modes, member_times = self._infer_modes(source, engines)

            for mode in ("none", "horizontal", "flip4"):
                inference_count = {"none": 1, "horizontal": 2, "flip4": 4}[mode]
                for member_index, label in enumerate(labels):
                    probability = member_modes[member_index][mode]
                    member_runtime = member_times[member_index] * inference_count / 4
                    self._record(
                        accumulators, case_rows, f"{label}/{mode}/raw_0.5",
                        sample["case_id"], probability >= .5, target, valid,
                        member_runtime,
                    )
                    processed = postprocessor(probability) if postprocessor else probability
                    self._record(
                        accumulators, case_rows, f"{label}/{mode}/calibrated_postprocessed",
                        sample["case_id"],
                        processed >= thresholds[member_index, :, None, None],
                        target, valid, member_runtime,
                    )

                ensemble_probability = np.mean(
                    [member[mode] for member in member_modes], axis=0,
                )
                ensemble_time = float(sum(member_times) * inference_count / 4)
                self._record(
                    accumulators, case_rows, f"ensemble/{mode}/raw_0.5",
                    sample["case_id"], ensemble_probability >= .5,
                    target, valid, ensemble_time,
                )
                processed = (
                    postprocessor(ensemble_probability)
                    if postprocessor else ensemble_probability
                )
                # This is a transparent interim threshold for comparing models.
                # A dedicated out-of-fold ensemble calibration can replace it.
                ensemble_threshold = np.mean(thresholds, axis=0)
                self._record(
                    accumulators, case_rows,
                    f"ensemble/{mode}/mean_calibrated_postprocessed",
                    sample["case_id"],
                    processed >= ensemble_threshold[:, None, None],
                    target, valid, ensemble_time,
                )
            if case_number % 10 == 0 or case_number == len(dataset):
                print(f"Evaluated {case_number}/{len(dataset)} test cases", flush=True)

        summary = [
            self._finalize(name, values, class_names)
            for name, values in accumulators.items()
        ]
        summary.sort(key=lambda row: row["vessel_dice"], reverse=True)
        result = {
            "runs": [str(path) for path in self.runs],
            "split": self.split, "case_count": len(dataset),
            "class_names": class_names,
            "threshold_note": (
                "Individual calibrated modes use their checkpoint thresholds; "
                "ensemble calibrated modes use the member-threshold mean."
            ),
            "runtime_seconds": perf_counter() - total_started,
            "object_consistency_dilation_px": self.object_dilation_px,
            "postprocessing_tuning": tuning,
            "summary": summary, "cases": case_rows,
        }
        (self.output / "evaluation.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8",
        )
        self._write_csv(summary, self.output / "summary.csv")
        self._plot(summary, "vessel_dice", self.output / "vessel_dice.png")
        self._plot(summary, "mean_dice", self.output / "mean_dice.png")
        self._plot_class_heatmap(summary, class_names, self.output / "per_class_heatmap.png")
        self._plot_case_distributions(case_rows, self.output / "case_distributions.png")
        self._plot_tta_effect(summary, self.output / "ensemble_tta_comparison.png")
        self._plot_ensemble_gain(case_rows, labels, self.output / "ensemble_gain.png")
        qualitative = self._qualitative_cases(
            dataset, case_rows, labels, engines, thresholds, postprocessor,
            class_names,
        )
        result["qualitative_cases"] = qualitative
        self.render_decision_report(result, self.output)
        (self.output / "evaluation.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8",
        )
        print(f"Results written to {self.output}", flush=True)
        for row in summary[:10]:
            print(
                f"{row['method']}: vessel={row['vessel_dice']:.4f} "
                f"mean={row['mean_dice']:.4f} runtime={row['mean_runtime_seconds']:.3f}s",
                flush=True,
            )
        return result

    @torch.inference_mode()
    def _tune_object_dilation(
        self, metadata, engines, thresholds, class_names, tool_indices,
        radii=(0, 2, 4, 6, 8, 10, 12, 16),
    ):
        """Tune one global component-linking radius on pooled OOF predictions."""
        accumulators = {
            int(radius): {
                "intersection": np.zeros(len(tool_indices), dtype=np.int64),
                "denominator": np.zeros(len(tool_indices), dtype=np.int64),
            }
            for radius in radii
        }
        cases = 0
        for member_index, (info, engine) in enumerate(zip(metadata, engines, strict=True)):
            validation_ids = tuple(info.get("validation_case_ids", ()))
            if not validation_ids:
                raise ValueError("postprocessing tuning requires validation_case_ids in every run")
            dataset = InMemoryNativeFundusDataset(self.raw_root, case_ids=validation_ids)
            for sample in dataset:
                source = torch.as_tensor(
                    sample["input"], dtype=torch.float32, device=self.device,
                )[None]
                member_modes, _ = self._infer_modes(source, (engine,))
                probability = member_modes[0]["flip4"]
                target = np.asarray(sample["target"] >= .5)[np.asarray(tool_indices)]
                valid = np.broadcast_to(
                    np.asarray(sample["valid"] >= .5), target.shape,
                )
                truth = target & valid
                for radius in radii:
                    processor = ToolObjectConsistencyPostprocessor(
                        tuple(tool_indices),
                        discovery_dilation_radius_px=int(radius),
                    )
                    processed = processor(probability)
                    prediction = (
                        processed[np.asarray(tool_indices)]
                        >= thresholds[member_index, np.asarray(tool_indices), None, None]
                    ) & valid
                    accumulator = accumulators[int(radius)]
                    accumulator["intersection"] += np.logical_and(
                        prediction, truth,
                    ).sum(axis=(1, 2), dtype=np.int64)
                    accumulator["denominator"] += (
                        prediction.sum(axis=(1, 2), dtype=np.int64)
                        + truth.sum(axis=(1, 2), dtype=np.int64)
                    )
                cases += 1
            print(
                f"Postprocessing tuning: member {member_index + 1}/{len(engines)} "
                f"on {len(dataset)} held-out validation cases", flush=True,
            )
        rows = []
        tool_names = [class_names[index] for index in tool_indices]
        for radius in radii:
            values = accumulators[int(radius)]
            dice = np.where(
                values["denominator"] > 0,
                2 * values["intersection"] / np.maximum(values["denominator"], 1),
                1.,
            )
            rows.append({
                "radius_px": int(radius), "mean_tool_dice": float(dice.mean()),
                "dice_by_tool": dict(zip(tool_names, dice.tolist(), strict=True)),
            })
        best = max(rows, key=lambda row: row["mean_tool_dice"])
        figure, axis = plt.subplots(figsize=(9, 5))
        bars = axis.bar(
            [str(row["radius_px"]) for row in rows],
            [row["mean_tool_dice"] for row in rows],
        )
        axis.bar_label(bars, fmt="%.3f", padding=2)
        axis.set(
            xlabel="Component discovery dilation radius (px)",
            ylabel="Pooled out-of-fold tool Dice", ylim=(0, 1),
            title=f"Object-consistency tuning · selected {best['radius_px']} px",
        )
        axis.grid(axis="y", alpha=.2); figure.tight_layout()
        figure.savefig(
            self.output / "postprocessing_dilation_tuning.png",
            dpi=190, bbox_inches="tight",
        ); plt.close(figure)
        tuning = {
            "source": "pooled member-specific validation folds",
            "tta": "flip4", "cases": cases,
            "best_radius_px": best["radius_px"], "candidates": rows,
        }
        (self.output / "postprocessing_dilation_tuning.json").write_text(
            json.dumps(tuning, indent=2) + "\n", encoding="utf-8",
        )
        print(
            f"Selected object-consistency dilation: {best['radius_px']} px "
            f"(OOF tool Dice {best['mean_tool_dice']:.4f})", flush=True,
        )
        return tuning

    @classmethod
    def render_decision_report(cls, result: dict, output: str | Path) -> dict:
        """Create focused no-TTA and flip4 individual-versus-ensemble reports."""
        output = Path(output); output.mkdir(parents=True, exist_ok=True)
        report = {
            "no_tta_postprocessed": cls._render_decision_mode(
                result, output, mode="none",
            ),
            "flip4_postprocessed": cls._render_decision_mode(
                result, output, mode="flip4",
            ),
        }
        (output / "decision_summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8",
        )
        return report

    @classmethod
    def _render_decision_mode(cls, result: dict, output: Path, *, mode: str) -> dict:
        """Render one like-for-like TTA mode with calibrated postprocessing."""
        output = Path(output); output.mkdir(parents=True, exist_ok=True)
        class_names = tuple(result["class_names"])
        run_labels = [Path(path).name for path in result["runs"]]
        member_methods = [
            f"{label}/{mode}/calibrated_postprocessed" for label in run_labels
        ]
        ensemble_method = f"ensemble/{mode}/mean_calibrated_postprocessed"
        wanted = (*member_methods, ensemble_method)
        summary_by_method = {row["method"]: row for row in result["summary"]}
        missing = [method for method in wanted if method not in summary_by_method]
        if missing:
            raise ValueError(f"evaluation is missing decision methods: {missing}")
        display_names = [
            *(f"Member {index + 1}" for index in range(len(member_methods))),
            "Ensemble",
        ]
        selected = [summary_by_method[method] for method in wanted]
        metric_names = ("vessels", *class_names[1:], "mean")
        matrix = np.asarray([
            [
                *(row["dice_by_class"][name] for name in class_names),
                row["mean_dice"],
            ]
            for row in selected
        ])
        best_member = matrix[:-1].max(axis=0)
        ensemble = matrix[-1]
        gains = ensemble - best_member

        cases_by_method = {
            method: {
                row["case_id"]: row for row in result["cases"]
                if row["method"] == method
            }
            for method in wanted
        }
        common_cases = sorted(set.intersection(*(
            set(rows) for rows in cases_by_method.values()
        )))
        vessel_index = class_names.index("vessels")
        best_member_case_mean, best_member_case_vessel = [], []
        ensemble_case_mean, ensemble_case_vessel = [], []
        for case_id in common_cases:
            member_rows = [cases_by_method[method][case_id] for method in member_methods]
            ensemble_row = cases_by_method[ensemble_method][case_id]
            best_member_case_mean.append(max(row["mean_dice"] for row in member_rows))
            best_member_case_vessel.append(max(row["dice_per_class"][vessel_index] for row in member_rows))
            ensemble_case_mean.append(ensemble_row["mean_dice"])
            ensemble_case_vessel.append(ensemble_row["dice_per_class"][vessel_index])
        mean_delta = np.asarray(ensemble_case_mean) - np.asarray(best_member_case_mean)
        vessel_delta = np.asarray(ensemble_case_vessel) - np.asarray(best_member_case_vessel)

        figure = plt.figure(figsize=(16, 11))
        grid = figure.add_gridspec(2, 2, height_ratios=(1.25, 1))
        axis = figure.add_subplot(grid[0, :])
        x = np.arange(len(metric_names)); width = .8 / len(selected)
        for index, (name, values) in enumerate(zip(display_names, matrix, strict=True)):
            bars = axis.bar(
                x + (index - (len(selected) - 1) / 2) * width,
                values, width, label=name,
                edgecolor="black" if name == "Ensemble" else None,
                linewidth=1.6 if name == "Ensemble" else 0,
            )
            if name == "Ensemble":
                axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        axis.set_xticks(x, metric_names, rotation=20, ha="right")
        mode_title = "No TTA" if mode == "none" else mode
        axis.set(
            ylabel="Dataset-level Dice", ylim=(0, 1),
            title=f"Test-set decision: individuals versus ensemble · {mode_title}",
        )
        axis.legend(ncol=4); axis.grid(axis="y", alpha=.2)

        gain_axis = figure.add_subplot(grid[1, 0])
        colors = ["tab:green" if value >= 0 else "tab:red" for value in gains]
        bars = gain_axis.bar(metric_names, gains, color=colors)
        gain_axis.bar_label(bars, fmt="%+.3f", fontsize=9, padding=2)
        limit = max(.01, float(np.abs(gains).max()) * 1.35)
        gain_axis.axhline(0, color="black", linewidth=1)
        gain_axis.set(
            ylabel="Ensemble − best individual Dice", ylim=(-limit, limit),
            title="Aggregate ensemble gain",
        )
        gain_axis.tick_params(axis="x", rotation=25); gain_axis.grid(axis="y", alpha=.2)

        case_axis = figure.add_subplot(grid[1, 1])
        case_axis.boxplot(
            (mean_delta, vessel_delta), showfliers=True,
        )
        case_axis.set_xticks((1, 2), ("Mean Dice", "Vessel Dice"))
        case_axis.axhline(0, color="black", linewidth=1)
        case_axis.set(
            ylabel="Ensemble − best member per case",
            title=(
                f"Per-case gains · ensemble wins mean {np.mean(mean_delta > 0):.1%} · "
                f"vessel {np.mean(vessel_delta > 0):.1%}"
            ),
        )
        case_axis.grid(axis="y", alpha=.2)
        figure.tight_layout()
        tag = "no_tta" if mode == "none" else mode
        figure.savefig(
            output / f"decision_{tag}_individual_vs_ensemble.png",
            dpi=200, bbox_inches="tight",
        )
        plt.close(figure)

        rows = []
        for display_name, method, values in zip(display_names, wanted, matrix, strict=True):
            rows.append({
                "model": display_name, "method": method,
                **{f"dice_{name}": float(value) for name, value in zip(metric_names, values, strict=True)},
            })
        cls._write_flat_csv(
            rows, output / f"decision_{tag}_individual_vs_ensemble.csv",
        )
        report = {
            "setting": f"{mode_title} + checkpoint-calibrated thresholds + object consistency",
            "models": rows,
            "ensemble_gain_over_best_individual": {
                name: float(value) for name, value in zip(metric_names, gains, strict=True)
            },
            "per_case": {
                "cases": len(common_cases),
                "mean_dice_mean_gain_vs_best_member": float(mean_delta.mean()),
                "mean_dice_win_rate_vs_best_member": float(np.mean(mean_delta > 0)),
                "vessel_dice_mean_gain_vs_best_member": float(vessel_delta.mean()),
                "vessel_dice_win_rate_vs_best_member": float(np.mean(vessel_delta > 0)),
            },
        }
        (output / f"decision_{tag}_summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8",
        )
        return report

    def _infer_modes(self, source, engines):
        member_modes, member_times = [], []
        for engine in engines:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            started = perf_counter()
            transformed = []
            for dimensions in self.TTA_DIMENSIONS:
                augmented = torch.flip(source, dimensions) if dimensions else source
                probability = torch.sigmoid(engine._infer(augmented))
                restored = torch.flip(probability, dimensions) if dimensions else probability
                transformed.append(restored[0].float().cpu().numpy())
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            member_times.append(perf_counter() - started)
            member_modes.append({
                "none": transformed[0],
                "horizontal": np.mean(transformed[:2], axis=0),
                "flip4": np.mean(transformed, axis=0),
            })
        return member_modes, member_times

    @torch.inference_mode()
    def _qualitative_cases(
        self, dataset, case_rows, labels, engines, thresholds, postprocessor,
        class_names,
    ):
        target_method = "ensemble/flip4/mean_calibrated_postprocessed"
        ensemble_rows = sorted(
            (row for row in case_rows if row["method"] == target_method),
            key=lambda row: row["mean_dice"],
        )
        if not ensemble_rows:
            return []
        quantiles = {
            "worst": 0., "lower_quartile": .25, "median": .5,
            "upper_quartile": .75, "best": 1.,
        }
        selected = {
            name: ensemble_rows[int(round(fraction * (len(ensemble_rows) - 1)))]["case_id"]
            for name, fraction in quantiles.items()
        }
        member_methods = {f"{label}/flip4/calibrated_postprocessed" for label in labels}
        by_case: dict[str, list[float]] = {}
        for row in case_rows:
            if row["method"] in member_methods:
                by_case.setdefault(row["case_id"], []).append(float(row["mean_dice"]))
        disagreement = max(
            by_case, key=lambda case_id: np.std(by_case[case_id])
        )
        selected["highest_member_disagreement"] = disagreement
        directory = self.output / "qualitative"
        directory.mkdir(exist_ok=True)
        index_by_id = {case_id: index for index, case_id in enumerate(dataset.case_ids)}
        records = []
        for category, case_id in selected.items():
            sample = dataset[index_by_id[case_id]]
            source = torch.as_tensor(
                sample["input"], dtype=torch.float32, device=self.device,
            )[None]
            member_modes, _ = self._infer_modes(source, engines)
            member_masks = []
            for index, modes in enumerate(member_modes):
                probability = modes["flip4"]
                processed = postprocessor(probability) if postprocessor else probability
                member_masks.append(processed >= thresholds[index, :, None, None])
            ensemble_masks = {}
            ensemble_threshold = thresholds.mean(axis=0)[:, None, None]
            for mode in ("none", "horizontal", "flip4"):
                probability = np.mean([member[mode] for member in member_modes], axis=0)
                processed = postprocessor(probability) if postprocessor else probability
                ensemble_masks[mode] = processed >= ensemble_threshold
            target = np.asarray(sample["target"] >= .5)
            panels = [
                ("Ground truth", target),
                *((f"Member {index + 1} · flip4", mask) for index, mask in enumerate(member_masks)),
                *((f"Ensemble · {mode}", ensemble_masks[mode]) for mode in ("none", "horizontal", "flip4")),
            ]
            overview = directory / f"{category}__{case_id}.png"
            vessel = directory / f"{category}__{case_id}__vessels.png"
            self._plot_qualitative_overview(
                np.moveaxis(sample["input"], 0, -1), panels, class_names,
                category, case_id, overview,
            )
            self._plot_vessel_comparison(
                np.moveaxis(sample["input"], 0, -1), panels,
                class_names.index("vessels"), category, case_id, vessel,
            )
            records.append({
                "category": category, "case_id": case_id,
                "overview": str(overview.relative_to(self.output)),
                "vessels": str(vessel.relative_to(self.output)),
            })
        return records

    @staticmethod
    def _record(accumulators, rows, method, case_id, prediction, target, valid, runtime):
        included = np.broadcast_to(valid, target.shape)
        prediction = np.asarray(prediction, dtype=bool) & included
        truth = np.asarray(target, dtype=bool) & included
        intersection = np.logical_and(prediction, truth).sum(axis=(1, 2), dtype=np.int64)
        denominator = prediction.sum(axis=(1, 2), dtype=np.int64) + truth.sum(axis=(1, 2), dtype=np.int64)
        dice = np.where(denominator > 0, 2 * intersection / np.maximum(denominator, 1), 1.)
        item = accumulators.setdefault(method, {
            "intersection": np.zeros_like(intersection),
            "denominator": np.zeros_like(denominator), "runtimes": [],
        })
        item["intersection"] += intersection
        item["denominator"] += denominator
        item["runtimes"].append(float(runtime))
        rows.append({
            "case_id": case_id, "method": method,
            "dice_per_class": dice.tolist(), "mean_dice": float(dice.mean()),
            "runtime_seconds": float(runtime),
        })

    @staticmethod
    def _finalize(method, values, class_names):
        denominator = values["denominator"]
        dice = np.where(
            denominator > 0,
            2 * values["intersection"] / np.maximum(denominator, 1), 1.,
        )
        by_class = dict(zip(class_names, dice.tolist(), strict=True))
        return {
            "method": method, "dice_by_class": by_class,
            "mean_dice": float(dice.mean()),
            "vessel_dice": float(by_class.get("vessels", np.nan)),
            "mean_runtime_seconds": float(np.mean(values["runtimes"])),
        }

    @staticmethod
    def _build_model(metadata, classes):
        model_class = {
            "standard": FundusConvNeXtUNet,
            "high_resolution": FundusHighResolutionConvNeXtUNet,
            "nnunet_v2_faithful": FundusNNUNetV2,
            "nnunet_modern": FundusNNUNetV2,
            "nnunet_modern_vessel_rest": FundusNNUNetV2VesselRest,
            "nnunet_modern_class_refine": FundusNNUNetV2ClassRefine,
        }.get(metadata.get("model_variant", "standard"))
        if model_class is None:
            raise ValueError(f"unknown model variant: {metadata.get('model_variant')}")
        return model_class(classes, pretrained=False)

    @staticmethod
    def _read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write_csv(rows, path):
        flattened = []
        for row in rows:
            flattened.append({
                "method": row["method"], "mean_dice": row["mean_dice"],
                "vessel_dice": row["vessel_dice"],
                "mean_runtime_seconds": row["mean_runtime_seconds"],
                **{f"dice_{name}": value for name, value in row["dice_by_class"].items()},
            })
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(flattened[0]))
            writer.writeheader(); writer.writerows(flattened)

    @staticmethod
    def _write_flat_csv(rows, path):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    @staticmethod
    def _plot(rows, metric, path):
        ordered = sorted(rows, key=lambda row: row[metric], reverse=True)
        figure, axis = plt.subplots(figsize=(14, max(6, .34 * len(ordered))))
        positions = np.arange(len(ordered))
        axis.barh(positions, [row[metric] for row in ordered])
        axis.set_yticks(positions, [row["method"] for row in ordered], fontsize=7)
        axis.invert_yaxis(); axis.set(xlabel=metric, xlim=(0, 1), title=metric.replace("_", " ").title())
        axis.grid(axis="x", alpha=.2); figure.tight_layout()
        figure.savefig(path, dpi=180, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _plot_class_heatmap(rows, class_names, path):
        ordered = sorted(rows, key=lambda row: row["vessel_dice"], reverse=True)
        matrix = np.asarray([
            [row["dice_by_class"][name] for name in class_names] for row in ordered
        ])
        figure, axis = plt.subplots(figsize=(10, max(7, .34 * len(ordered))))
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set_xticks(np.arange(len(class_names)), class_names, rotation=25, ha="right")
        axis.set_yticks(np.arange(len(ordered)), [row["method"] for row in ordered], fontsize=7)
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                axis.text(
                    column_index, row_index, f"{value:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if value < .55 else "black",
                )
        axis.set_title("Dataset-level Dice by class")
        figure.colorbar(image, ax=axis, label="Dice")
        figure.tight_layout(); figure.savefig(path, dpi=180, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _plot_case_distributions(case_rows, path):
        methods = sorted({
            row["method"] for row in case_rows
            if "calibrated_postprocessed" in row["method"]
        })
        values = [
            [row["mean_dice"] for row in case_rows if row["method"] == method]
            for method in methods
        ]
        figure, axis = plt.subplots(figsize=(15, max(7, .42 * len(methods))))
        axis.boxplot(values, vert=False, showfliers=True)
        axis.set_yticks(np.arange(1, len(methods) + 1), methods)
        axis.set(xlabel="Per-case mean Dice", xlim=(0, 1), title="Held-out case distribution")
        axis.tick_params(axis="y", labelsize=7); axis.grid(axis="x", alpha=.2)
        figure.tight_layout(); figure.savefig(path, dpi=180, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _plot_tta_effect(summary, path):
        rows = {
            row["method"]: row for row in summary
            if row["method"].startswith("ensemble/")
        }
        modes = ("none", "horizontal", "flip4")
        variants = ("raw_0.5", "mean_calibrated_postprocessed")
        x = np.arange(len(modes)); width = .36
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for axis, metric in zip(axes, ("vessel_dice", "mean_dice"), strict=True):
            for index, variant in enumerate(variants):
                values = [rows[f"ensemble/{mode}/{variant}"][metric] for mode in modes]
                bars = axis.bar(x + (index - .5) * width, values, width, label=variant)
                axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
            axis.set_xticks(x, modes); axis.set(title=metric.replace("_", " ").title(), ylim=(0, 1))
            axis.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Dice"); axes[1].legend(fontsize=8)
        figure.suptitle("Ensemble TTA and postprocessing comparison")
        figure.tight_layout(); figure.savefig(path, dpi=180, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _plot_ensemble_gain(case_rows, labels, path):
        ensemble_method = "ensemble/flip4/mean_calibrated_postprocessed"
        member_methods = {
            f"{label}/flip4/calibrated_postprocessed" for label in labels
        }
        ensemble = {
            row["case_id"]: row for row in case_rows if row["method"] == ensemble_method
        }
        members: dict[str, list[dict]] = {}
        for row in case_rows:
            if row["method"] in member_methods:
                members.setdefault(row["case_id"], []).append(row)
        case_ids = sorted(set(ensemble) & set(members))
        best_member = [max(row["mean_dice"] for row in members[case_id]) for case_id in case_ids]
        ensemble_values = [ensemble[case_id]["mean_dice"] for case_id in case_ids]
        figure, axis = plt.subplots(figsize=(7, 7))
        axis.scatter(best_member, ensemble_values, alpha=.65, s=28)
        axis.plot((0, 1), (0, 1), "--", color="black", linewidth=1)
        gains = np.asarray(ensemble_values) - np.asarray(best_member)
        axis.set(
            xlabel="Best individual member · per-case mean Dice",
            ylabel="Ensemble flip4 · per-case mean Dice",
            xlim=(0, 1), ylim=(0, 1),
            title=f"Ensemble vs best member · mean gain {gains.mean():+.3f}",
        )
        axis.grid(alpha=.2); figure.tight_layout()
        figure.savefig(path, dpi=180, bbox_inches="tight"); plt.close(figure)

    @classmethod
    def _plot_qualitative_overview(
        cls, image, panels, class_names, category, case_id, path,
    ):
        figure, axes = plt.subplots(2, 4, figsize=(18, 10))
        axes = axes.ravel()
        axes[0].imshow(np.clip(image, 0, 1)); axes[0].set_title("Microscope image")
        for axis, (title, mask) in zip(axes[1:], panels, strict=True):
            axis.imshow(cls._color_mask(mask))
            axis.set_title(title)
        for axis in axes:
            axis.axis("off")
        legend = " · ".join(f"{index}: {name}" for index, name in enumerate(class_names))
        figure.suptitle(f"{category.replace('_', ' ').title()} · {case_id}\n{legend}", fontsize=12)
        figure.tight_layout(); figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _plot_vessel_comparison(image, panels, vessel_index, category, case_id, path):
        truth = panels[0][1][vessel_index]
        figure, axes = plt.subplots(2, 4, figsize=(18, 10))
        axes = axes.ravel()
        axes[0].imshow(np.clip(image, 0, 1)); axes[0].set_title("Microscope image")
        for axis, (title, mask) in zip(axes[1:], panels, strict=True):
            vessel = mask[vessel_index]
            tp = vessel & truth; fp = vessel & ~truth; fn = ~vessel & truth
            error = np.zeros((*truth.shape, 3), dtype=np.float32)
            error[tp] = (0.1, .9, .2); error[fp] = (1., .15, .1); error[fn] = (.15, .35, 1.)
            denominator = int(vessel.sum() + truth.sum())
            dice = 1. if denominator == 0 else 2 * int(tp.sum()) / denominator
            axis.imshow(error); axis.set_title(f"{title}\nDice={dice:.3f}")
        for axis in axes:
            axis.axis("off")
        figure.suptitle(
            f"Vessel errors · {category.replace('_', ' ').title()} · {case_id}\n"
            "green=TP, red=FP, blue=FN", fontsize=12,
        )
        figure.tight_layout(); figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure)

    @staticmethod
    def _color_mask(mask):
        colors = np.asarray([
            (1., .15, .15), (.15, 1., .25), (.15, .5, 1.),
            (1., .75, .1), (.85, .2, 1.),
        ], dtype=np.float32)
        channels = min(mask.shape[0], len(colors))
        colored = np.tensordot(mask[:channels].astype(np.float32), colors[:channels], axes=(0, 0))
        return np.clip(colored, 0, 1)
