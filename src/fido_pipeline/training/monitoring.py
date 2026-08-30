"""Portable JSON records with optional TensorBoard visualization."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
import math
from pathlib import Path
import subprocess
import sys

import torch


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _flatten_scalars(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(_flatten_scalars(item, f"{prefix}/{key}" if prefix else str(key)))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        result[prefix] = float(value)
    return result


class TrainingRunMonitor:
    """Write recoverable metadata/metrics and mirror scalars to TensorBoard."""

    def __init__(self, output: str | Path, metadata: dict) -> None:
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output / "metrics.jsonl"
        self.metadata = {
            **metadata,
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": self.environment_metadata(),
        }
        self._write_metadata()
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.output / "tensorboard"))
            self.metadata["tensorboard"] = "available"
        except ImportError:
            self.writer = None
            self.metadata["tensorboard"] = "unavailable: install the training extra"
        self._write_metadata()

    def log_epoch(self, row: dict) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=_json_default, sort_keys=True) + "\n")
        if self.writer is not None:
            epoch = int(row["epoch"])
            for name, value in _flatten_scalars(row).items():
                if name != "epoch":
                    self.writer.add_scalar(name, value, epoch)
            self.writer.flush()

    def finish(
        self, *, status: str, epochs: int, best_score: float,
        test_metrics: dict | None = None, validation_thresholds: dict | None = None,
    ) -> None:
        self.metadata.update({
            "status": status,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_epochs": int(epochs),
            "best_selection_score": float(best_score) if math.isfinite(best_score) else None,
        })
        if test_metrics is not None:
            self.metadata["test"] = test_metrics
        if validation_thresholds is not None:
            self.metadata["validation_thresholds"] = validation_thresholds
        self._write_metadata()
        if self.writer is not None:
            self.writer.close()

    def _write_metadata(self):
        (self.output / "run.json").write_text(
            json.dumps(self.metadata, default=_json_default, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def environment_metadata() -> dict:
        try:
            commit = subprocess.run(
                ("git", "rev-parse", "HEAD"), check=True, capture_output=True,
                text=True, timeout=5,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
        return {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "git_commit": commit,
        }
