"""Generate OCT-space semantic labels from microscope labels and FIDO GT."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class OCTTarget:
    probability: NDArray[np.float32]
    valid: NDArray[np.float32]
    native_to_microscope: NDArray[np.float64]
    case_id: str
    class_names: tuple[str, ...]


class OCTTargetGenerator:
    """Inverse-warp microscope masks into the native OCT en-face grid.

    FIDO ground truth maps normalized OCT coordinates to microscope pixels.
    Native OCT pixels first map through ``x_norm=1-2*x/W`` and
    ``y_norm=2*y/H-1``. The raw en-face rendering then requires the explicit
    horizontal mirror represented by ``horizontal_mirror``; no rotation is
    applied.
    """

    def __init__(
        self, *, interpolation: int = cv2.INTER_LINEAR,
        horizontal_mirror: bool = True,
    ) -> None:
        self.interpolation = int(interpolation)
        self.horizontal_mirror = bool(horizontal_mirror)

    def generate(
        self,
        *,
        case_id: str,
        microscope_probability: NDArray,
        normalized_oct_to_microscope: NDArray,
        native_shape: tuple[int, int],
        class_names: tuple[str, ...],
    ) -> OCTTarget:
        probability = np.asarray(microscope_probability, dtype=np.float32)
        ground_truth = np.asarray(normalized_oct_to_microscope, dtype=np.float64)
        if probability.ndim != 3 or probability.shape[0] != len(class_names):
            raise ValueError("microscope_probability must be CxHxW and match class_names")
        if ground_truth.shape != (3, 3) or not np.isfinite(ground_truth).all():
            raise ValueError("normalized OCT-to-microscope transform must be finite 3x3")
        height, width = map(int, native_shape)
        if height <= 0 or width <= 0:
            raise ValueError("native_shape must be positive")
        pixel_to_normalized = np.array(
            [[-2.0 / width, 0, 1], [0, 2.0 / height, -1], [0, 0, 1]],
            dtype=np.float64,
        )
        native_to_microscope = ground_truth @ pixel_to_normalized
        microscope_to_native = np.linalg.inv(native_to_microscope)
        warped = np.stack([
            cv2.warpPerspective(
                channel, microscope_to_native, (width, height),
                flags=self.interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            for channel in probability
        ]).astype(np.float32)
        source_valid = np.ones(probability.shape[1:], dtype=np.float32)
        valid = cv2.warpPerspective(
            source_valid, microscope_to_native, (width, height),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(np.float32)
        if self.horizontal_mirror:
            warped = np.flip(warped, axis=2).copy()
            valid = np.fliplr(valid).copy()
            mirrored_to_unmirrored = np.array(
                [[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64,
            )
            native_to_microscope = native_to_microscope @ mirrored_to_unmirrored
        return OCTTarget(
            probability=np.ascontiguousarray(np.clip(warped, 0, 1)),
            valid=np.ascontiguousarray(valid[None]),
            native_to_microscope=native_to_microscope / native_to_microscope[2, 2],
            case_id=case_id,
            class_names=tuple(class_names),
        )


class OCTTargetStore:
    """Materialize native-resolution OCT targets with complete provenance."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, case_id: str) -> Path:
        return self.root / f"{case_id}.npz"

    def save(self, target: OCTTarget, *, overwrite: bool = False) -> Path:
        path = self.path(target.case_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not overwrite:
            return path
        np.savez_compressed(
            path,
            probability=target.probability,
            valid=target.valid,
            native_to_microscope=target.native_to_microscope,
            class_names=np.asarray(target.class_names),
            case_id=np.asarray(target.case_id),
        )
        return path

    def load(self, case_id: str) -> OCTTarget:
        path = self.path(case_id)
        with np.load(path) as data:
            return OCTTarget(
                probability=np.asarray(data["probability"], dtype=np.float32),
                valid=np.asarray(data["valid"], dtype=np.float32),
                native_to_microscope=np.asarray(data["native_to_microscope"], dtype=np.float64),
                case_id=str(data["case_id"]),
                class_names=tuple(map(str, data["class_names"])),
            )

    def write_manifest(self, records: list[dict]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "manifest.json"
        path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        return path
