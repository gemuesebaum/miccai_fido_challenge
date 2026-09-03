"""Small explicit AMP trainer for the independent segmentation models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as functional

from .augmentation import apply_projection_mode
from .monitoring import TrainingRunMonitor


@dataclass(frozen=True, slots=True)
class TrainerConfiguration:
    epochs: int = 40
    encoder_learning_rate: float = 1e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "plateau"
    warmup_epochs: int = 0
    polynomial_power: float = 0.9
    freeze_encoder_epochs: int = 0
    gradient_clip_norm: float = 1.0
    input_shape: tuple[int, int] = (512, 512)
    # When False, the batch is fed to the model at whatever resolution it
    # already is (native full frame) -- no bilinear pre-resize to input_shape.
    # Downsampling then happens only implicitly, through the model's own
    # strided/pooling layers, so it can still see the complete object extent
    # a fixed-canvas resize would otherwise blur away.
    resize_input: bool = True
    input_channel_names: tuple[str, ...] | None = None
    class_names: tuple[str, ...] = (
        "vessels", "ilm", "forceps", "endoilluminator", "cannula",
    )
    vessel_class_name: str | None = "vessels"
    tool_class_names: tuple[str, ...] = ("forceps", "endoilluminator", "cannula")
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    scheduler_monitor: str = "selection_score"
    minimum_learning_rate: float = 1e-6
    hard_dice_threshold: float = 0.5
    # "sigmoid" for every independent per-class/multilabel profile. Use
    # "background_reference_softmax" (matching ExclusiveClassSegmentationLoss)
    # when background is trained as a genuine competing class rather than an
    # implicit all-zero label -- see segmentation_inference.py's ``_activate``
    # for the identical conversion used at deployment/analysis time.
    probability_activation: str = "sigmoid"
    ema_decay: float = 0.999
    use_ema: bool = True
    calibrate_validation_thresholds: bool = True
    save_latest_checkpoint: bool = False
    sliding_window_roi_size: tuple[int, int] | None = None
    sliding_window_overlap: float = 0.5
    sliding_window_batch_size: int = 4
    device: str = "auto"


class SegmentationTrainer:
    def __init__(
        self, model, loss, configuration: TrainerConfiguration, output: str | Path,
        *, augmentation=None, validation_projection_modes: tuple[str, ...] = ("all",),
        run_metadata: dict | None = None,
    ) -> None:
        self.model = model
        self.loss = loss
        self.configuration = configuration
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            "cuda" if configuration.device == "auto" and torch.cuda.is_available()
            else "cpu" if configuration.device == "auto" else configuration.device
        )
        self.model.to(self.device); self.loss.to(self.device)
        self.ema_model = (
            torch.optim.swa_utils.AveragedModel(
                self.model,
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(configuration.ema_decay),
                use_buffers=True,
            ) if configuration.use_ema else None
        )
        self.augmentation = None if augmentation is None else augmentation.to(self.device)
        self.validation_projection_modes = tuple(validation_projection_modes)
        if not self.validation_projection_modes:
            raise ValueError("at least one validation projection mode is required")
        encoder_parameters, head_parameters = [], []
        for name, parameter in model.named_parameters():
            (encoder_parameters if "segmenter.features" in name or name.startswith("features") else head_parameters).append(parameter)
        self.encoder_parameters = encoder_parameters
        parameter_groups = [
            {"params": encoder_parameters, "lr": configuration.encoder_learning_rate},
            {"params": head_parameters, "lr": configuration.head_learning_rate},
        ]
        if configuration.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(parameter_groups, weight_decay=configuration.weight_decay)
        elif configuration.optimizer == "sgd_nesterov":
            self.optimizer = torch.optim.SGD(
                parameter_groups, momentum=.99, nesterov=True,
                weight_decay=configuration.weight_decay,
            )
        else:
            raise ValueError("optimizer must be adamw or sgd_nesterov")
        if configuration.scheduler_monitor not in {"selection_score", "validation_loss"}:
            raise ValueError("scheduler_monitor must be selection_score or validation_loss")
        scheduler_mode = "min" if configuration.scheduler_monitor == "validation_loss" else "max"
        if configuration.scheduler == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode=scheduler_mode, factor=configuration.scheduler_factor,
                patience=configuration.scheduler_patience,
                min_lr=configuration.minimum_learning_rate,
            )
        elif configuration.scheduler in {"poly", "cosine"}:
            warmup = configuration.warmup_epochs
            epochs = configuration.epochs
            def schedule(epoch):
                if warmup and epoch < warmup:
                    return max(1e-3, (epoch + 1) / warmup)
                progress = (epoch - warmup) / max(1, epochs - warmup - 1)
                progress = min(max(progress, 0.), 1.)
                if configuration.scheduler == "poly":
                    return max(1e-3, (1 - progress) ** configuration.polynomial_power)
                return max(1e-3, .5 * (1 + np.cos(np.pi * progress)))
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        else:
            raise ValueError("scheduler must be plateau, poly, or cosine")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.monitor = TrainingRunMonitor(self.output, {
            **dict(run_metadata or {}),
            "trainer_configuration": asdict(configuration),
            "model_class": type(model).__name__,
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "augmentation": (
                None if self.augmentation is None else asdict(self.augmentation.configuration)
            ),
            "validation_projection_modes": self.validation_projection_modes,
        })

    def fit(self, train_loader, validation_loader, test_loader=None) -> list[dict]:
        history, best, stale_epochs = [], float("-inf"), 0
        run_started = perf_counter()
        status = "complete"
        try:
            for epoch in range(self.configuration.epochs):
                frozen = epoch < self.configuration.freeze_encoder_epochs
                for parameter in self.encoder_parameters:
                    parameter.requires_grad_(not frozen)
                train = self._epoch(train_loader, training=True)
                validation = self._epoch(
                    validation_loader, training=False,
                    projection_mode=self.validation_projection_modes[0],
                )
                validation_ema = (
                    self._epoch(
                        validation_loader, training=False,
                        projection_mode=self.validation_projection_modes[0],
                        model=self.ema_model,
                    ) if self.ema_model is not None else validation
                )
                validation_modes = {self.validation_projection_modes[0]: validation}
                for mode in self.validation_projection_modes[1:]:
                    validation_modes[mode] = self._epoch(
                        validation_loader, training=False, projection_mode=mode,
                    )
                row = {
                    "epoch": epoch + 1, "encoder_frozen": frozen,
                    "train": train, "validation": validation,
                    "validation_ema": validation_ema,
                    "validation_projection_modes": validation_modes,
                    "elapsed_seconds": perf_counter() - run_started,
                }
                history.append(row)
                self.monitor.log_epoch(row)
                standard_score = float(validation["selection_score"])
                ema_score = float(validation_ema["selection_score"])
                selected_variant = "ema" if ema_score > standard_score else "standard"
                selected_validation = validation_ema if selected_variant == "ema" else validation
                score = max(standard_score, ema_score)
                scheduler_value = (
                    float(validation["loss"])
                    if self.configuration.scheduler_monitor == "validation_loss" else score
                )
                if self.configuration.scheduler == "plateau":
                    self.scheduler.step(scheduler_value)
                else:
                    self.scheduler.step()
                improved = score > best + self.configuration.early_stopping_min_delta
                if improved:
                    best, stale_epochs = score, 0
                    self._checkpoint(
                        "best.pt", epoch, history, model_variant=selected_variant,
                    )
                else:
                    stale_epochs += 1
                vessel_name = self.configuration.vessel_class_name
                vessel_dice = selected_validation["dice_by_class"].get(vessel_name, float("nan"))
                train_vessel_dice = train["dice_by_class"].get(
                    vessel_name, float("nan")
                )
                vessel_hard_dice = selected_validation["hard_dice_by_class"].get(
                    vessel_name, float("nan")
                )
                learning_rates = [group["lr"] for group in self.optimizer.param_groups]
                print(
                    f"Epoch {epoch + 1:03d}/{self.configuration.epochs:03d} | "
                    f"train loss {train['loss']:.4f} dice {train['mean_dice']:.4f} "
                    f"vessel {train_vessel_dice:.4f} | "
                    f"val loss {validation['loss']:.4f} dice {validation['mean_dice']:.4f} "
                    f"vessel soft/hard {vessel_dice:.4f}/{vessel_hard_dice:.4f} | "
                    f"score {score:.4f} ({selected_variant}){' BEST' if improved else ''} | "
                    f"lr {learning_rates[0]:.1e}/{learning_rates[1]:.1e} | "
                    f"stale {stale_epochs}/{self.configuration.early_stopping_patience} | "
                    f"{row['elapsed_seconds'] / 60:.1f} min total",
                    flush=True,
                )
                if self.configuration.save_latest_checkpoint:
                    self._checkpoint("latest.pt", epoch, history, resumable=True)
                (self.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
                if stale_epochs >= self.configuration.early_stopping_patience:
                    status = "early_stopped"
                    print(
                        f"Early stopping at epoch {epoch + 1}: best validation "
                        f"score {best:.4f}, no improvement for "
                        f"{self.configuration.early_stopping_patience} epochs.",
                        flush=True,
                    )
                    break
        except Exception:
            self.monitor.finish(status="failed", epochs=len(history), best_score=best)
            raise
        final_epoch = int(history[-1]["epoch"]) - 1
        if self.ema_model is not None:
            self._checkpoint("final_ema.pt", final_epoch, history, model_variant="ema")
            # Backward-compatible alias without serializing the same large
            # state dict twice on quota-constrained cluster filesystems.
            self._checkpoint_alias("final_ema.pt", "final.pt")
        else:
            self._checkpoint("final_ema.pt", final_epoch, history, model_variant="standard")
            self._checkpoint_alias("final_ema.pt", "final.pt")
        print(
            "Final checkpoints: best.pt (validation-selected), "
            f"final_ema.pt (epoch {final_epoch + 1})",
            flush=True,
        )
        test_metrics = None
        calibrated_thresholds = None
        if self.configuration.calibrate_validation_thresholds:
            checkpoint = torch.load(
                self.output / "best.pt", map_location=self.device, weights_only=False,
            )
            self.model.load_state_dict(checkpoint["model"])
            calibrated_thresholds = self._calibrate_thresholds(validation_loader)
            (self.output / "thresholds.json").write_text(
                json.dumps(calibrated_thresholds, indent=2) + "\n", encoding="utf-8",
            )
            print(
                "Validation thresholds: " + ", ".join(
                    f"{name}={value:.3f}" for name, value in
                    calibrated_thresholds["threshold_by_class"].items()
                ), flush=True,
            )
        if test_loader is not None:
            checkpoint = torch.load(self.output / "best.pt", map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
            modes = {
                mode: self._epoch(test_loader, training=False, projection_mode=mode)
                for mode in self.validation_projection_modes
            }
            test_metrics = {
                "checkpoint": "best.pt", "checkpoint_epoch": int(checkpoint["epoch"]),
                "model_variant": checkpoint.get("model_variant", "standard"),
                "class_thresholds": checkpoint.get("class_thresholds", {}),
                "primary_mode": self.validation_projection_modes[0],
                "metrics": modes[self.validation_projection_modes[0]],
                "projection_modes": modes,
            }
            (self.output / "test.json").write_text(
                json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8",
            )
            primary = test_metrics["metrics"]
            vessel_name = self.configuration.vessel_class_name
            vessel_dice = primary["dice_by_class"].get(vessel_name, float("nan"))
            print(
                f"Test complete using best epoch {checkpoint['epoch']} | "
                f"loss {primary['loss']:.4f} dice {primary['mean_dice']:.4f} "
                f"vessel {vessel_dice:.4f} | details: {self.output / 'test.json'}",
                flush=True,
            )
            checkpoint_comparison = {}
            for name in ("best.pt", "final_ema.pt"):
                destination = self.output / name
                if not destination.is_file():
                    continue
                try:
                    candidate = torch.load(
                        destination, map_location=self.device, weights_only=False,
                    )
                except Exception as error:
                    checkpoint_comparison[name] = {
                        "error": f"{type(error).__name__}: {error}",
                    }
                    print(f"WARNING: cannot evaluate {destination}: {error}", flush=True)
                    continue
                self.model.load_state_dict(candidate["model"])
                candidate_modes = {
                    mode: self._epoch(test_loader, training=False, projection_mode=mode)
                    for mode in self.validation_projection_modes
                }
                checkpoint_comparison[name] = {
                    "epoch": int(candidate["epoch"]),
                    "model_variant": candidate.get("model_variant", "standard"),
                    "class_thresholds": candidate.get("class_thresholds", {}),
                    "primary_mode": self.validation_projection_modes[0],
                    "metrics": candidate_modes[self.validation_projection_modes[0]],
                    "projection_modes": candidate_modes,
                }
            (self.output / "test_checkpoint_comparison.json").write_text(
                json.dumps(checkpoint_comparison, indent=2) + "\n", encoding="utf-8",
            )
        self.monitor.finish(
            status=status, epochs=len(history), best_score=best, test_metrics=test_metrics,
            validation_thresholds=calibrated_thresholds,
        )
        return history

    def fit_fixed_epochs(self, train_loader) -> list[dict]:
        """Train on all supplied data for a fixed schedule and save final EMA.

        This is the final-model path after hyperparameters and epoch count have
        already been selected using disjoint development folds. It deliberately
        performs no validation, threshold calibration, or early stopping.
        """
        if self.configuration.scheduler == "plateau":
            raise ValueError("fixed all-data training requires cosine or poly scheduling")
        history = []
        run_started = perf_counter()
        best_train_score = float("-inf")
        try:
            for epoch in range(self.configuration.epochs):
                frozen = epoch < self.configuration.freeze_encoder_epochs
                for parameter in self.encoder_parameters:
                    parameter.requires_grad_(not frozen)
                train = self._epoch(train_loader, training=True)
                self.scheduler.step()
                row = {
                    "epoch": epoch + 1, "encoder_frozen": frozen,
                    "train": train, "elapsed_seconds": perf_counter() - run_started,
                }
                history.append(row); self.monitor.log_epoch(row)
                best_train_score = max(best_train_score, float(train["selection_score"]))
                vessel = train["dice_by_class"].get(
                    self.configuration.vessel_class_name, float("nan")
                )
                learning_rates = [group["lr"] for group in self.optimizer.param_groups]
                print(
                    f"Epoch {epoch + 1:03d}/{self.configuration.epochs:03d} | "
                    f"train loss {train['loss']:.4f} dice {train['mean_dice']:.4f} "
                    f"vessel {vessel:.4f} | "
                    f"lr {learning_rates[0]:.1e}/{learning_rates[1]:.1e} | "
                    f"{row['elapsed_seconds'] / 60:.1f} min total",
                    flush=True,
                )
                (self.output / "history.json").write_text(
                    json.dumps(history, indent=2) + "\n", encoding="utf-8",
                )
            variant = "ema" if self.ema_model is not None else "standard"
            if self.ema_model is not None:
                self._checkpoint(
                    "final_ema.pt", self.configuration.epochs - 1, history,
                    model_variant="ema",
                )
                self._checkpoint_alias("final_ema.pt", "final.pt")
            else:
                self._checkpoint(
                    "final_ema.pt", self.configuration.epochs - 1, history,
                    model_variant="standard",
                )
                self._checkpoint_alias("final_ema.pt", "final.pt")
            self.monitor.finish(
                status="complete", epochs=len(history), best_score=best_train_score,
            )
            print(
                f"Final all-data checkpoint saved: {self.output / 'final.pt'} "
                f"({variant}, {len(history)} epochs)", flush=True,
            )
            return history
        except Exception:
            self.monitor.finish(
                status="failed", epochs=len(history), best_score=best_train_score,
            )
            raise

    def _epoch(
        self, loader, *, training: bool, projection_mode: str | None = None,
        model=None,
    ) -> dict:
        active_model = self.model if model is None else model
        active_model.train(training)
        totals: dict[str, list] = {}
        started = perf_counter()
        hard_intersection = torch.zeros(
            len(self.configuration.class_names), dtype=torch.float64
        )
        hard_denominator = torch.zeros_like(hard_intersection)
        for batch in loader:
            source = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            valid = batch["valid"].to(self.device, non_blocking=True)
            if self.configuration.resize_input and (
                training or self.configuration.sliding_window_roi_size is None
            ):
                source, target, valid = self._resize(source, target, valid)
            if training and self.augmentation is not None:
                source, target, valid = self.augmentation(source, target, valid)
            elif projection_mode is not None and source.shape[1] == 3:
                source = apply_projection_mode(source, projection_mode)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training), torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
            ):
                logits = self._predict(active_model, source, training=training)
                loss, metrics = self.loss(logits, target, valid)
                with torch.no_grad():
                    primary_logits = (
                        logits["logits"] if isinstance(logits, dict)
                        else logits[0] if isinstance(logits, (tuple, list)) else logits
                    )
                    prediction = self._activate(primary_logits) >= self.configuration.hard_dice_threshold
                    truth = target >= 0.5
                    included = valid >= 0.5
                    prediction = prediction & included
                    truth = truth & included
                    axes = (0, 2, 3)
                    hard_intersection += (
                        prediction & truth
                    ).sum(dim=axes).double().cpu()
                    hard_denominator += (
                        prediction.sum(dim=axes) + truth.sum(dim=axes)
                    ).double().cpu()
            if training:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.configuration.gradient_clip_norm)
                self.scaler.step(self.optimizer); self.scaler.update()
                if self.ema_model is not None:
                    self.ema_model.update_parameters(self.model)
            for name, value in metrics.items():
                array = value.float().cpu().numpy()
                totals.setdefault(name, []).append(array)
        result = {}
        for name, values in totals.items():
            stacked = np.stack(values)
            result[name] = np.mean(stacked, axis=0).tolist()
        dice = np.asarray(result["dice_per_class"], dtype=float)
        if len(dice) != len(self.configuration.class_names):
            raise ValueError(
                f"loss returned {len(dice)} class Dice values for "
                f"{len(self.configuration.class_names)} configured classes"
            )
        result["dice_by_class"] = {
            name: float(value)
            for name, value in zip(self.configuration.class_names, dice, strict=True)
        }
        result["mean_dice"] = float(dice.mean())
        hard_dice = torch.where(
            hard_denominator > 0,
            2 * hard_intersection / hard_denominator.clamp_min(1),
            torch.ones_like(hard_denominator),
        ).numpy()
        result["hard_dice_threshold"] = self.configuration.hard_dice_threshold
        result["hard_dice_per_class"] = hard_dice.tolist()
        result["hard_dice_by_class"] = {
            name: float(value)
            for name, value in zip(
                self.configuration.class_names, hard_dice, strict=True
            )
        }
        result["hard_mean_dice"] = float(hard_dice.mean())
        vessel_name = self.configuration.vessel_class_name
        vessel_index = (
            self.configuration.class_names.index(vessel_name)
            if vessel_name is not None and vessel_name in self.configuration.class_names else None
        )
        tool_indices = [
            self.configuration.class_names.index(name)
            for name in self.configuration.tool_class_names
            if name in self.configuration.class_names
        ]
        vessel_cldice = 1.0 - float(result["cldice_loss"])
        tool_mean = float(dice[tool_indices].mean()) if tool_indices else 0.0
        result["vessel_cldice"] = vessel_cldice
        result["tool_mean_dice"] = tool_mean
        result["selection_score"] = (
            .5 * float(dice[vessel_index]) + .3 * vessel_cldice + .2 * tool_mean
            if vessel_index is not None else result["mean_dice"]
        )
        result["runtime_seconds"] = perf_counter() - started
        return result

    def _activate(self, logits):
        if self.configuration.probability_activation == "sigmoid":
            return torch.sigmoid(logits)
        if self.configuration.probability_activation == "background_reference_softmax":
            background = torch.zeros_like(logits[:, :1])
            return torch.softmax(torch.cat([background, logits], dim=1), dim=1)[:, 1:]
        raise ValueError(
            f"unknown probability_activation: {self.configuration.probability_activation}"
        )

    def _resize(self, source, target, valid):
        shape = self.configuration.input_shape
        source = functional.interpolate(source, size=shape, mode="bilinear", align_corners=False)
        target = functional.interpolate(target, size=shape, mode="bilinear", align_corners=False)
        valid = functional.interpolate(valid, size=shape, mode="nearest")
        return source, target, valid

    def _predict(self, model, source, *, training: bool):
        roi = self.configuration.sliding_window_roi_size
        if training or roi is None or all(
            size <= window for size, window in zip(source.shape[-2:], roi, strict=True)
        ):
            return model(source)
        from monai.inferers import sliding_window_inference
        return sliding_window_inference(
            source, roi_size=roi,
            sw_batch_size=self.configuration.sliding_window_batch_size,
            predictor=model, overlap=self.configuration.sliding_window_overlap,
            mode="gaussian", sigma_scale=.125,
        )

    @torch.inference_mode()
    def _calibrate_thresholds(self, loader) -> dict:
        self.model.eval()
        bins = 1001
        positives = torch.zeros((len(self.configuration.class_names), bins), dtype=torch.float64)
        negatives = torch.zeros_like(positives)
        for batch in loader:
            source = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            valid = batch["valid"].to(self.device, non_blocking=True)
            if self.configuration.resize_input and self.configuration.sliding_window_roi_size is None:
                source, target, valid = self._resize(source, target, valid)
            if source.shape[1] == 3:
                source = apply_projection_mode(source, self.validation_projection_modes[0])
            probability = self._activate(
                self._predict(self.model, source, training=False)
            ).float()
            truth = target >= .5
            included = valid >= .5
            for class_index in range(probability.shape[1]):
                keep = included[:, 0]
                indices = (probability[:, class_index][keep] * (bins - 1)).round().long()
                labels = truth[:, class_index][keep]
                positives[class_index] += torch.bincount(
                    indices[labels], minlength=bins
                ).double().cpu()
                negatives[class_index] += torch.bincount(
                    indices[~labels], minlength=bins
                ).double().cpu()
        true_positive = torch.flip(
            torch.cumsum(torch.flip(positives, dims=(1,)), dim=1), dims=(1,)
        )
        false_positive = torch.flip(
            torch.cumsum(torch.flip(negatives, dims=(1,)), dim=1), dims=(1,)
        )
        total_positive = positives.sum(dim=1, keepdim=True)
        thresholds = np.linspace(.05, .95, 37)
        rows = []
        for threshold in thresholds:
            index = int(round(float(threshold) * (bins - 1)))
            tp = true_positive[:, index]
            fp = false_positive[:, index]
            fn = total_positive[:, 0] - tp
            dice = (2 * tp / (2 * tp + fp + fn).clamp_min(1)).numpy()
            rows.append({
                "threshold": float(threshold),
                "dice_by_class": {
                    name: float(value) for name, value in zip(
                        self.configuration.class_names, dice, strict=True
                    )
                },
                "mean_dice": float(dice.mean()),
            })
        threshold_by_class = {
            name: max(rows, key=lambda row: row["dice_by_class"][name])["threshold"]
            for name in self.configuration.class_names
        }
        best_dice_by_class = {
            name: max(row["dice_by_class"][name] for row in rows)
            for name in self.configuration.class_names
        }
        return {
            "source": "validation", "threshold_by_class": threshold_by_class,
            "best_dice_by_class": best_dice_by_class, "sweep": rows,
        }

    def _checkpoint(
        self, name, epoch, history, *, model_variant: str = "standard",
        resumable: bool = False,
    ):
        model = self.ema_model.module if model_variant == "ema" else self.model
        payload = {
            "model": model.state_dict(),
            "model_variant": model_variant,
            "epoch": epoch + 1, "configuration": asdict(self.configuration),
            "resolved_device": str(self.device),
            "validation_projection_modes": self.validation_projection_modes,
            "augmentation": (
                None if self.augmentation is None else asdict(self.augmentation.configuration)
            ),
        }
        if resumable:
            payload.update({
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "ema_model": (
                    None if self.ema_model is None else self.ema_model.module.state_dict()
                ),
                "history": history,
            })
        self._atomic_torch_save(payload, self.output / name)

    @staticmethod
    def _atomic_torch_save(payload: dict, destination: Path) -> None:
        temporary = destination.with_name(f".{destination.name}.tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _checkpoint_alias(self, source_name: str, destination_name: str) -> None:
        """Atomically hard-link a compatibility name without duplicating weights."""
        source = self.output / source_name
        destination = self.output / destination_name
        temporary = self.output / f".{destination_name}.link"
        temporary.unlink(missing_ok=True)
        os.link(source, temporary)
        os.replace(temporary, destination)
