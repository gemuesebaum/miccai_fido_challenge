"""Small explicit AMP trainer for the independent segmentation models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as functional

from .augmentation import apply_projection_mode


@dataclass(frozen=True, slots=True)
class TrainerConfiguration:
    epochs: int = 40
    encoder_learning_rate: float = 1e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    freeze_encoder_epochs: int = 0
    gradient_clip_norm: float = 1.0
    input_shape: tuple[int, int] = (512, 512)
    device: str = "auto"


class SegmentationTrainer:
    def __init__(
        self, model, loss, configuration: TrainerConfiguration, output: str | Path,
        *, augmentation=None, validation_projection_modes: tuple[str, ...] = ("all",),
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
        self.augmentation = None if augmentation is None else augmentation.to(self.device)
        self.validation_projection_modes = tuple(validation_projection_modes)
        if not self.validation_projection_modes:
            raise ValueError("at least one validation projection mode is required")
        encoder_parameters, head_parameters = [], []
        for name, parameter in model.named_parameters():
            (encoder_parameters if "segmenter.features" in name or name.startswith("features") else head_parameters).append(parameter)
        self.encoder_parameters = encoder_parameters
        self.optimizer = torch.optim.AdamW([
            {"params": encoder_parameters, "lr": configuration.encoder_learning_rate},
            {"params": head_parameters, "lr": configuration.head_learning_rate},
        ], weight_decay=configuration.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")

    def fit(self, train_loader, validation_loader) -> list[dict]:
        history, best = [], float("inf")
        run_started = perf_counter()
        for epoch in range(self.configuration.epochs):
            frozen = epoch < self.configuration.freeze_encoder_epochs
            for parameter in self.encoder_parameters:
                parameter.requires_grad_(not frozen)
            train = self._epoch(train_loader, training=True)
            validation = self._epoch(
                validation_loader, training=False,
                projection_mode=self.validation_projection_modes[0],
            )
            validation_modes = {self.validation_projection_modes[0]: validation}
            for mode in self.validation_projection_modes[1:]:
                validation_modes[mode] = self._epoch(
                    validation_loader, training=False, projection_mode=mode,
                )
            row = {
                "epoch": epoch + 1, "encoder_frozen": frozen,
                "train": train, "validation": validation,
                "validation_projection_modes": validation_modes,
                "elapsed_seconds": perf_counter() - run_started,
            }
            history.append(row)
            print(json.dumps(row))
            if validation["loss"] < best:
                best = validation["loss"]
                self._checkpoint("best.pt", epoch, history)
            self._checkpoint("latest.pt", epoch, history)
            (self.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        return history

    def _epoch(self, loader, *, training: bool, projection_mode: str | None = None) -> dict:
        self.model.train(training)
        totals: dict[str, list] = {}
        started = perf_counter()
        for batch in loader:
            source = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            valid = batch["valid"].to(self.device, non_blocking=True)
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
                logits = self.model(source)
                loss, metrics = self.loss(logits, target, valid)
            if training:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.configuration.gradient_clip_norm)
                self.scaler.step(self.optimizer); self.scaler.update()
            for name, value in metrics.items():
                array = value.float().cpu().numpy()
                totals.setdefault(name, []).append(array)
        result = {}
        for name, values in totals.items():
            stacked = np.stack(values)
            result[name] = np.mean(stacked, axis=0).tolist()
        result["runtime_seconds"] = perf_counter() - started
        return result

    def _resize(self, source, target, valid):
        shape = self.configuration.input_shape
        source = functional.interpolate(source, size=shape, mode="bilinear", align_corners=False)
        target = functional.interpolate(target, size=shape, mode="bilinear", align_corners=False)
        valid = functional.interpolate(valid, size=shape, mode="nearest")
        return source, target, valid

    def _checkpoint(self, name, epoch, history):
        torch.save({
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "epoch": epoch + 1, "configuration": asdict(self.configuration),
            "history": history, "resolved_device": str(self.device),
            "validation_projection_modes": self.validation_projection_modes,
            "augmentation": (
                None if self.augmentation is None else asdict(self.augmentation.configuration)
            ),
        }, self.output / name)
