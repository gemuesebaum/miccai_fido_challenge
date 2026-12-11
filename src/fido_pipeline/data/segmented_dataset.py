"""Lazy reader for paired out-of-fold FIDO segmentation predictions."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


CompositeKind = Literal["binary", "probability"]


@dataclass(frozen=True, slots=True)
class SegmentedFidoCaseRef:
    case_id: str
    root: Path

    @property
    def scenario(self) -> str:
        return self.case_id.rsplit("_", 1)[0]

    @property
    def frame_id(self) -> str:
        return self.case_id.rsplit("_", 1)[1]

    def probability_path(self, modality: Literal["projection", "stereo"]) -> Path:
        return self.root / modality / "probabilities" / f"{self.case_id}.npz"

    def composite_path(
        self, modality: Literal["projection", "stereo"], kind: CompositeKind
    ) -> Path:
        return self.root / modality / "pngs" / f"{self.case_id}__{kind}.png"

    @property
    def transform_path(self) -> Path:
        return self.root / "ground_truth_transformations" / f"{self.case_id}.json"


@dataclass(slots=True)
class SegmentedFidoCase:
    """One paired projection/stereo prediction with registration ground truth."""

    CLASS_NAMES = (
        "vessels",
        "ilm",
        "forceps",
        "endoilluminator",
        "cannula",
    )

    case_id: str
    scenario: str
    frame_id: str
    projection_probability: NDArray[np.float32]
    stereo_probability: NDArray[np.float32]
    projection_binary_rgb: NDArray[np.uint8]
    stereo_binary_rgb: NDArray[np.uint8]
    projection_probability_rgb: NDArray[np.uint8]
    stereo_probability_rgb: NDArray[np.uint8]
    normalized_projection_to_stereo: NDArray[np.float64]

    def __post_init__(self) -> None:
        for name in ("projection_probability", "stereo_probability"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 3 or value.shape[0] != len(self.CLASS_NAMES):
                raise ValueError(
                    f"{name} must have shape (5,H,W), got {value.shape}"
                )
        matrix = np.asarray(self.normalized_projection_to_stereo)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("normalized_projection_to_stereo must be a finite 3x3 matrix")

    def matching_pair(
        self,
        *,
        kind: CompositeKind = "binary",
        projection_shape: tuple[int, int] | None = (512, 512),
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Return ``(stereo_fixed, projection_moving)`` RGB images for matching."""
        if kind == "binary":
            fixed, moving = self.stereo_binary_rgb, self.projection_binary_rgb
        elif kind == "probability":
            fixed, moving = self.stereo_probability_rgb, self.projection_probability_rgb
        else:
            raise ValueError("kind must be 'binary' or 'probability'")
        if projection_shape is not None and moving.shape[:2] != projection_shape:
            height, width = projection_shape
            if height <= 0 or width <= 0:
                raise ValueError("projection_shape dimensions must be positive")
            interpolation = cv2.INTER_NEAREST if kind == "binary" else cv2.INTER_LINEAR
            moving = cv2.resize(moving, (width, height), interpolation=interpolation)
        return np.ascontiguousarray(fixed), np.ascontiguousarray(moving)

    def class_pair(
        self,
        classes: str | Sequence[str],
        *,
        threshold: float = 0.5,
        soft: bool = False,
        projection_shape: tuple[int, int] | None = (512, 512),
        foreground_rgb: tuple[int, int, int] = (255, 255, 255),
        require_bilateral_presence: bool = False,
        minimum_foreground_pixels: int = 1,
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Render selected corresponding classes as RGB on a black background."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        requested = (classes,) if isinstance(classes, str) else tuple(classes)
        if not requested:
            raise ValueError("at least one class must be selected")
        unknown = sorted(set(requested) - set(self.CLASS_NAMES))
        if unknown:
            raise ValueError(f"unknown classes {unknown}; choose from {self.CLASS_NAMES}")
        if minimum_foreground_pixels <= 0:
            raise ValueError("minimum_foreground_pixels must be positive")
        if require_bilateral_presence:
            shared = set(self.shared_classes(
                threshold=threshold,
                minimum_foreground_pixels=minimum_foreground_pixels,
            ))
            requested = tuple(name for name in requested if name in shared)
            if not requested:
                raise ValueError(
                    "none of the requested classes has sufficient foreground in both modalities"
                )
        indices = [self.CLASS_NAMES.index(name) for name in requested]

        def render(probability: NDArray[np.float32]) -> NDArray[np.uint8]:
            confidence = np.max(probability[indices], axis=0)
            alpha = confidence if soft else (confidence >= threshold).astype(np.float32)
            color = np.asarray(foreground_rgb, dtype=np.float32)
            return np.round(alpha[..., None] * color).clip(0, 255).astype(np.uint8)

        fixed = render(self.stereo_probability)
        moving = render(self.projection_probability)
        if projection_shape is not None and moving.shape[:2] != projection_shape:
            height, width = projection_shape
            interpolation = cv2.INTER_LINEAR if soft else cv2.INTER_NEAREST
            moving = cv2.resize(moving, (width, height), interpolation=interpolation)
        return np.ascontiguousarray(fixed), np.ascontiguousarray(moving)

    def class_presence(
        self,
        *,
        threshold: float = 0.5,
        minimum_foreground_pixels: int = 1,
    ) -> dict[str, dict[str, int | bool]]:
        """Report thresholded class support independently in both modalities."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        if minimum_foreground_pixels <= 0:
            raise ValueError("minimum_foreground_pixels must be positive")
        report = {}
        for index, name in enumerate(self.CLASS_NAMES):
            projection_pixels = int((self.projection_probability[index] >= threshold).sum())
            stereo_pixels = int((self.stereo_probability[index] >= threshold).sum())
            report[name] = {
                "projection_pixels": projection_pixels,
                "stereo_pixels": stereo_pixels,
                "projection_present": projection_pixels >= minimum_foreground_pixels,
                "stereo_present": stereo_pixels >= minimum_foreground_pixels,
                "shared": (
                    projection_pixels >= minimum_foreground_pixels
                    and stereo_pixels >= minimum_foreground_pixels
                ),
            }
        return report

    def shared_classes(
        self,
        *,
        threshold: float = 0.5,
        minimum_foreground_pixels: int = 1,
    ) -> tuple[str, ...]:
        """Return classes with sufficient thresholded support in both modalities."""
        presence = self.class_presence(
            threshold=threshold,
            minimum_foreground_pixels=minimum_foreground_pixels,
        )
        return tuple(name for name in self.CLASS_NAMES if presence[name]["shared"])

    def projection_pixel_to_stereo(
        self, projection_shape: tuple[int, int] = (512, 512)
    ) -> NDArray[np.float64]:
        """Map horizontally flipped projection pixels to stereo pixels.

        The out-of-fold export uses ``x_norm = 1 - 2*x/W`` and
        ``y_norm = 2*y/H - 1``. ``projection_shape`` must match the moving RGB
        image passed to the matcher.
        """
        height, width = projection_shape
        pixel_to_normalized = np.array(
            [[-2.0 / width, 0.0, 1.0], [0.0, 2.0 / height, -1.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        result = self.normalized_projection_to_stereo @ pixel_to_normalized
        return result / result[2, 2]


class SegmentedFidoDataset(Sequence[SegmentedFidoCase]):
    """Index paired out-of-fold segmentations without eagerly loading their arrays."""

    def __init__(self, root: str | Path, *, strict: bool = True) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"segmented FIDO root not found: {self.root}")
        modality_ids = []
        for modality in ("projection", "stereo"):
            directory = self.root / modality / "probabilities"
            if not directory.is_dir():
                raise FileNotFoundError(f"missing probability directory: {directory}")
            modality_ids.append({path.stem for path in directory.glob("*.npz")})
        transform_ids = {
            path.stem
            for path in (self.root / "ground_truth_transformations").glob("*.json")
        }
        common = modality_ids[0] & modality_ids[1] & transform_ids
        union = modality_ids[0] | modality_ids[1] | transform_ids
        if strict and common != union:
            missing = sorted(union - common)
            raise ValueError(f"unpaired segmentation cases: {missing[:10]}")
        self.refs = tuple(SegmentedFidoCaseRef(case_id, self.root) for case_id in sorted(common))
        if not self.refs:
            raise ValueError(f"no paired segmentation cases found under {self.root}")

    def __len__(self) -> int:
        return len(self.refs)

    def __iter__(self) -> Iterator[SegmentedFidoCase]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int | slice) -> SegmentedFidoCase | list[SegmentedFidoCase]:
        if isinstance(index, slice):
            return [self._load(reference) for reference in self.refs[index]]
        return self._load(self.refs[index])

    @property
    def scenarios(self) -> tuple[str, ...]:
        return tuple(sorted({reference.scenario for reference in self.refs}))

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Canonical case IDs in deterministic dataset order."""
        return tuple(reference.case_id for reference in self.refs)

    def find(self, case_id: str) -> SegmentedFidoCase:
        """Find a case, accepting case-insensitive and numeric frame aliases.

        For example, ``scenario_01_0001`` resolves to the canonical out-of-fold
        export ID ``Scenario_01_00001``.
        """
        requested = str(case_id).strip()
        for reference in self.refs:
            if reference.case_id.casefold() == requested.casefold():
                return self._load(reference)
        try:
            requested_scenario, requested_frame = requested.rsplit("_", 1)
            frame_number = int(requested_frame)
        except (ValueError, TypeError):
            requested_scenario, frame_number = "", -1
        numeric_matches = [
            reference
            for reference in self.refs
            if reference.scenario.casefold() == requested_scenario.casefold()
            and int(reference.frame_id) == frame_number
        ]
        if len(numeric_matches) == 1:
            return self._load(numeric_matches[0])
        suggestions = get_close_matches(requested, self.case_ids, n=5, cutoff=0.35)
        hint = f" Nearby valid IDs: {suggestions}." if suggestions else ""
        raise KeyError(
            f"unknown segmented FIDO case: {case_id!r}.{hint} "
            f"Available scenarios: {self.scenarios}."
        )

    @staticmethod
    def _load(reference: SegmentedFidoCaseRef) -> SegmentedFidoCase:
        def probability(modality: Literal["projection", "stereo"]) -> NDArray[np.float32]:
            with np.load(reference.probability_path(modality)) as archive:
                if "probability" not in archive:
                    raise ValueError(f"missing 'probability' array in {reference.probability_path(modality)}")
                return np.asarray(archive["probability"], dtype=np.float32)

        def image(modality: Literal["projection", "stereo"], kind: CompositeKind) -> NDArray[np.uint8]:
            path = reference.composite_path(modality, kind)
            if not path.is_file():
                raise FileNotFoundError(f"missing segmentation composite: {path}")
            return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

        with reference.transform_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        return SegmentedFidoCase(
            case_id=reference.case_id,
            scenario=reference.scenario,
            frame_id=reference.frame_id,
            projection_probability=probability("projection"),
            stereo_probability=probability("stereo"),
            projection_binary_rgb=image("projection", "binary"),
            stereo_binary_rgb=image("stereo", "binary"),
            projection_probability_rgb=image("projection", "probability"),
            stereo_probability_rgb=image("stereo", "probability"),
            normalized_projection_to_stereo=np.asarray(metadata["matrix"], dtype=np.float64),
        )
