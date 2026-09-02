"""Create the portable model bundle consumed by the submission factory."""

from __future__ import annotations

from pathlib import Path

import torch


class SubmissionBundleBuilder:
    def __init__(self, *, configuration: dict | None = None) -> None:
        self.configuration = dict(configuration or {})
        self._fundus: list[dict] = []
        self._oct: list[dict] = []

    def add_fundus(self, checkpoint, *, architecture: str):
        self._fundus.append(self._model_spec(checkpoint, architecture))
        return self

    def add_oct(self, checkpoint, *, architecture: str):
        self._oct.append(self._model_spec(checkpoint, architecture))
        return self

    def build(self) -> dict:
        if not self._fundus or not self._oct:
            raise ValueError("at least one model is required for each modality")
        return {
            "schema_version": 1,
            "configuration": dict(self.configuration),
            "fundus_models": list(self._fundus),
            "oct_models": list(self._oct),
        }

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.build(), destination)
        return destination

    @staticmethod
    def _model_spec(checkpoint, architecture):
        checkpoint = Path(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        configuration = payload.get("configuration", {})
        class_names = tuple(configuration.get("class_names", ()))
        if not class_names:
            raise ValueError(f"checkpoint has no configured class names: {checkpoint}")
        thresholds = payload.get("class_thresholds", {})
        thresholds_path = checkpoint.parent / "thresholds.json"
        if not thresholds and thresholds_path.is_file():
            import json
            thresholds = json.loads(thresholds_path.read_text()).get(
                "threshold_by_class", {}
            )
        return {
            "architecture": architecture,
            "state_dict": payload["model"],
            "class_names": class_names,
            "class_thresholds": thresholds,
            "checkpoint_epoch": payload.get("epoch"),
            "checkpoint_variant": payload.get("model_variant", "standard"),
            "roi_size": configuration.get("sliding_window_roi_size"),
            "overlap": configuration.get("sliding_window_overlap", .5),
            "window_batch_size": configuration.get("sliding_window_batch_size", 4),
            "input_channel_names": configuration.get("input_channel_names"),
            "input_shape": configuration.get("input_shape"),
        }
