"""Versioned packed caches for canonical CF and OCT semantic masks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SemanticMaskCacheData:
    case_ids: tuple[str, ...]
    scenarios: tuple[str, ...]
    class_names: tuple[str, ...]
    masks: np.ndarray


class SemanticMaskCache:
    """Store binary N×C×H×W masks using width-wise bit packing."""

    @staticmethod
    def save(
        path: str | Path,
        *,
        case_ids: Sequence[str],
        scenarios: Sequence[str],
        class_names: Sequence[str],
        masks: np.ndarray,
    ) -> Path:
        destination = Path(path)
        array = np.asarray(masks, dtype=bool)
        if array.ndim != 4:
            raise ValueError("masks must have shape N,C,H,W")
        if array.shape[0] != len(case_ids) or array.shape[0] != len(scenarios):
            raise ValueError("case/scenario metadata length differs from masks")
        if array.shape[1] != len(class_names):
            raise ValueError("class_names length differs from mask channels")
        destination.parent.mkdir(parents=True, exist_ok=True)
        packed = np.packbits(array, axis=-1, bitorder="little")
        np.savez(
            destination,
            masks_packed=packed,
            original_width=np.asarray(array.shape[-1], dtype=np.int64),
            case_ids=np.asarray(case_ids),
            scenarios=np.asarray(scenarios),
            class_names=np.asarray(class_names),
            schema_version=np.asarray(1, dtype=np.int64),
        )
        return destination

    @staticmethod
    def load(path: str | Path) -> SemanticMaskCacheData:
        with np.load(Path(path), allow_pickle=False) as data:
            width = int(data["original_width"])
            masks = np.unpackbits(
                data["masks_packed"], axis=-1, count=width, bitorder="little",
            ).astype(bool)
            return SemanticMaskCacheData(
                case_ids=tuple(map(str, data["case_ids"])),
                scenarios=tuple(map(str, data["scenarios"])),
                class_names=tuple(map(str, data["class_names"])),
                masks=masks,
            )

    @staticmethod
    def write_manifest(path: str | Path, manifest: dict) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return destination
