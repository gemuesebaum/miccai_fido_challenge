from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FIDO_OCT_SHAPE = (128, 512, 512)
FIDO_MICROSCOPE_SHAPE = (1024, 1024)


@dataclass(frozen=True, slots=True)
class VolumeGeometry:
    """Geometry and orientation metadata for a three-dimensional OCT volume."""

    axis_order: tuple[str, str, str] = ("depth", "height", "width")
    spacing: tuple[float, float, float] | None = None
    source: Path | None = None
    expected_shape: tuple[int, int, int] | None = FIDO_OCT_SHAPE

    def __post_init__(self) -> None:
        if len(self.axis_order) != 3 or len(set(self.axis_order)) != 3:
            raise ValueError("axis_order must name three distinct axes")
        if "axial" not in self.axis_order and "depth" not in self.axis_order:
            raise ValueError("axis_order must contain an 'axial' or legacy 'depth' axis")
        if self.spacing is not None and (len(self.spacing) != 3 or any(v <= 0 for v in self.spacing)):
            raise ValueError("spacing must contain three positive values")

    @property
    def axial_axis(self) -> int:
        return self.axis_order.index("axial") if "axial" in self.axis_order else self.axis_order.index("depth")

    @property
    def enface_axes(self) -> tuple[int, int]:
        return tuple(index for index in range(3) if index != self.axial_axis)  # type: ignore[return-value]


@dataclass(slots=True)
class FidoCase:
    case_id: str
    oct_volume: NDArray[np.generic]
    microscope_image: NDArray[np.generic]
    geometry: VolumeGeometry = field(default_factory=VolumeGeometry)
    ground_truth: NDArray[np.floating] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        if self.oct_volume.ndim != 3:
            raise ValueError(f"oct_volume must be D×H×W, got {self.oct_volume.shape}")
        if min(self.oct_volume.shape) < 2:
            raise ValueError(f"oct_volume dimensions must be >=2, got {self.oct_volume.shape}")
        if self.microscope_image.ndim not in (2, 3):
            raise ValueError("microscope_image must be H×W or H×W×C")
        if self.microscope_image.ndim == 3 and self.microscope_image.shape[2] not in (1, 3, 4):
            raise ValueError("microscope_image channels must be 1, 3, or 4")
        if self.ground_truth is not None and self.ground_truth.shape != (3, 3):
            raise ValueError("ground_truth must be a 3×3 homography")
