"""Small project-owned adapter around the external RoMaV2 inference API."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .baseclass import MatchResult, Matcher


def _rgb_uint8(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    elif array.ndim != 3 or array.shape[2] not in (1, 3):
        raise ValueError(f"RoMaV2 input must be H×W or H×W×3, got {array.shape}")
    elif array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)

    if np.issubdtype(array.dtype, np.floating):
        finite = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
        if finite.min() < 0 or finite.max() > 1:
            lo, hi = np.percentile(finite, (1, 99))
            finite = np.zeros_like(finite) if hi <= lo else np.clip((finite - lo) / (hi - lo), 0, 1)
        array = np.round(finite * 255)
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


class RoMaV2Matcher(Matcher):
    """Return sparse pixel correspondences while hiding RoMa-specific tensors."""

    def __init__(
        self,
        *,
        repository: str | Path | None = None,
        num_correspondences: int = 1000,
        setting: str = "turbo",
        balanced_sampling: bool = True,
        model: Any | None = None,
    ) -> None:
        if num_correspondences < 4:
            raise ValueError("num_correspondences must be at least four")
        self.num_correspondences = num_correspondences
        self.setting = setting
        self.balanced_sampling = bool(balanced_sampling)
        if model is None:
            if repository is not None:
                source = Path(repository).resolve() / "src"
                if not source.is_dir():
                    raise FileNotFoundError(f"RoMaV2 source directory not found: {source}")
                if str(source) not in sys.path:
                    sys.path.insert(0, str(source))
            try:
                from romav2 import RoMaV2
            except ModuleNotFoundError as error:
                if error.name and error.name != "romav2":
                    raise ModuleNotFoundError(
                        f"RoMaV2 was found, but its dependency '{error.name}' is missing "
                        f"from {sys.executable}. Install the project's pipeline extra "
                        "(uv sync --extra pipeline)."
                    ) from error
                raise ImportError(
                    "RoMaV2 not found: run scripts/setup_external.py romav2 "
                    "or pass repository=Path('external/romav2')."
                ) from error
            model = RoMaV2()
        self.model = model
        if hasattr(self.model, "apply_setting"):
            self.model.apply_setting(setting)
        self.model.balanced_sampling = self.balanced_sampling

    def match(self, fixed: NDArray[np.generic], moving: NDArray[np.generic]) -> MatchResult:
        fixed_rgb, moving_rgb = _rgb_uint8(fixed), _rgb_uint8(moving)
        started = perf_counter()
        dense = self.model.match(fixed_rgb, moving_rgb)
        matches, confidence, _, _ = self.model.sample(dense, self.num_correspondences)
        points_fixed, points_moving = self.model.to_pixel_coordinates(
            matches,
            fixed_rgb.shape[0], fixed_rgb.shape[1],
            moving_rgb.shape[0], moving_rgb.shape[1],
        )
        runtime_ms = (perf_counter() - started) * 1000
        return MatchResult(
            points_fixed=points_fixed.detach().cpu().numpy().astype(np.float32),
            points_moving=points_moving.detach().cpu().numpy().astype(np.float32),
            confidence=confidence.detach().cpu().numpy().reshape(-1).astype(np.float32),
            method=f"romav2-{self.setting}",
            runtime_ms=runtime_ms,
            diagnostics={
                "fixed_shape": fixed_rgb.shape[:2],
                "moving_shape": moving_rgb.shape[:2],
                "requested_correspondences": self.num_correspondences,
                "balanced_sampling": self.balanced_sampling,
            },
        )
