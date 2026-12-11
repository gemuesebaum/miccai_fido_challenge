from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from collections.abc import Iterator

import numpy as np
from PIL import Image

from .models import FIDO_MICROSCOPE_SHAPE, FIDO_OCT_SHAPE, FidoCase, VolumeGeometry


@dataclass(frozen=True, slots=True)
class FidoCaseRef:
    """Location of one official FIDO Task-2 scenario/frame pair."""

    scenario: str
    frame_id: str
    scenario_dir: Path

    @property
    def case_id(self) -> str:
        return f"{self.scenario}_{self.frame_id}"

    @property
    def volume_dir(self) -> Path:
        return self.scenario_dir / "iOCT Microscope" / "Volume" / self.frame_id

    @property
    def microscope_path(self) -> Path:
        return self.scenario_dir / "Stereo Left" / self.frame_id / "microscope.png"

    @property
    def numerical_path(self) -> Path:
        return self.scenario_dir / "Numerical" / f"{self.frame_id}.json"


class FidoDataset:
    """Read the directory format used by FIDO's official ingestion program.

    The reader deliberately follows the official intersection rule: a frame is
    discoverable only when both ``Numerical/<id>.json`` and
    ``Stereo Left/<id>/`` exist. OCT may be absent in ablation cases.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        expected_oct_shape: tuple[int, int, int] | None = FIDO_OCT_SHAPE,
        expected_microscope_shape: tuple[int, int] | None = FIDO_MICROSCOPE_SHAPE,
        strict_shapes: bool = False,
    ) -> None:
        candidate = Path(root)
        task_root = candidate / "Task 2" if (candidate / "Task 2").is_dir() else candidate
        if not task_root.is_dir():
            raise FileNotFoundError(f"FIDO Task-2 root does not exist: {task_root}")
        self.root = task_root
        self.expected_oct_shape = expected_oct_shape
        self.expected_microscope_shape = expected_microscope_shape
        self.strict_shapes = strict_shapes
        self._cases = self._discover()
        if not self._cases:
            raise FileNotFoundError(f"No complete FIDO scenario/frame pairs found below {task_root}")

    def _discover(self) -> tuple[FidoCaseRef, ...]:
        cases: list[FidoCaseRef] = []
        for scenario_dir in sorted(path for path in self.root.iterdir() if path.is_dir()):
            numerical = scenario_dir / "Numerical"
            stereo = scenario_dir / "Stereo Left"
            if not numerical.is_dir() or not stereo.is_dir():
                continue
            numerical_ids = {path.stem for path in numerical.glob("*.json")}
            stereo_ids = {path.name for path in stereo.iterdir() if path.is_dir()}
            cases.extend(
                FidoCaseRef(scenario_dir.name, frame_id, scenario_dir)
                for frame_id in sorted(numerical_ids & stereo_ids)
            )
        return tuple(cases)

    def __len__(self) -> int:
        return len(self._cases)

    def __iter__(self) -> Iterator[FidoCase]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> FidoCase:
        return self.load(self._cases[index])

    @property
    def references(self) -> tuple[FidoCaseRef, ...]:
        return self._cases

    def load(self, reference: FidoCaseRef) -> FidoCase:
        volume = self._load_volume(reference)
        with Image.open(reference.microscope_path) as image:
            microscope = np.asarray(image.convert("RGB"), dtype=np.uint8)
        metadata, homography = self._load_numerical(reference.numerical_path)
        self._validate_shape("microscope", microscope.shape[:2], self.expected_microscope_shape)
        if volume is None:
            raise ValueError(f"Task-2 case {reference.case_id} has no OCT volume")
        self._validate_shape("OCT", volume.shape, self.expected_oct_shape)
        return FidoCase(
            case_id=reference.case_id,
            oct_volume=volume,
            microscope_image=microscope,
            geometry=VolumeGeometry(
                axis_order=("slow_scan", "axial", "fast_scan"),
                source=reference.volume_dir.resolve(),
                expected_shape=self.expected_oct_shape,
            ),
            ground_truth=homography,
            metadata={"scenario": reference.scenario, "frame_id": reference.frame_id, "numerical": metadata},
        )

    def _load_volume(self, reference: FidoCaseRef) -> np.ndarray | None:
        if not reference.volume_dir.is_dir():
            return None
        slice_paths = sorted(reference.volume_dir.glob("*.png"))
        if not slice_paths:
            return None
        slices: list[np.ndarray] = []
        shape: tuple[int, int] | None = None
        for path in slice_paths:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"), dtype=np.uint8)
            if shape is None:
                shape = array.shape
            elif array.shape != shape:
                raise ValueError(f"Inconsistent OCT slice shape in {reference.volume_dir}: {array.shape} != {shape}")
            slices.append(array)
        return np.stack(slices, axis=0)

    @staticmethod
    def _load_numerical(path: Path) -> tuple[dict[str, object], np.ndarray | None]:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        raw = data.get("Ground Truth", {}).get("Task 2")
        homography = None if raw is None else np.asarray(raw, dtype=np.float64)
        if homography is not None and homography.shape != (3, 3):
            raise ValueError(f"Task-2 ground truth in {path} is not 3×3")
        return data, homography

    def _validate_shape(
        self, label: str, actual: tuple[int, ...], expected: tuple[int, ...] | None
    ) -> None:
        if self.strict_shapes and expected is not None and tuple(actual) != tuple(expected):
            raise ValueError(f"Unexpected {label} shape {actual}; expected {expected}")
