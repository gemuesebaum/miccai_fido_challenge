"""Tip-anchored crop sampling for ``TipCropRefinementConvNeXtUNet``.

Three crop categories per case, built from the same tool_keypoints_v1
ground truth ``ToolKeypointDataset`` already consumes:

- **tip** crops: centered (with translation jitter simulating a realistic
  wrong upstream anchor) on a genuine ground-truth tip point.
- **empty** crops: contain no tool pixels at all.
- **shaft** crops ("tool, but not tip"): contain real tool pixels, but the
  crop *window* has zero overlap with an exclusion disk around every tip
  point in the case -- the realistic hard negative for a keypoint-driven
  anchor that lands somewhere else on the tool (handle/shaft), not in
  empty space. The exclusion check is an exact rectangle-to-point
  distance, not a center-distance proxy -- a flat center-distance radius
  does not transfer correctly across crop sizes (worst case is the tip
  sitting on the crop's diagonal, at ``crop_size / sqrt(2)`` closer to the
  crop edge than a naive center check would suggest).

``TipCropDataset`` draws all three stochastically (fresh jitter/case every
call) at a fixed ratio for training. ``TipCropEvaluationDataset``
precomputes one deterministic crop per category per ground-truth tip
instance ONCE at construction (not per epoch) for validation/test, so
metrics stay comparable across checkpoints and model variants. When a case
has multiple tip instances, each gets its own crop in every category --
duplicate/overlapping crops from tips that happen to be close together are
expected and not deduplicated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from fido_pipeline.data.fido_dataset import FidoCaseRef, FidoDataset

from .datasets import OCT_PROJECTION_PRESETS
from .semantic_mask_cache import SemanticMaskCache

TOOL_CLASS_NAMES = ("forceps", "endoilluminator", "cannula")
CATEGORY_TIP, CATEGORY_EMPTY, CATEGORY_SHAFT = "tip", "empty", "shaft"


def rectangle_distance_to_point(top: int, left: int, size: int, point_xy: tuple[float, float]) -> float:
    """Distance from ``point_xy`` to the nearest point of the axis-aligned
    ``size``x``size`` square with corner ``(top, left)`` -- 0 if the point
    is inside the square. Exact for any crop size, unlike a center-distance
    proxy (see module docstring)."""
    x, y = point_xy
    dx = max(left - x, 0.0, x - (left + size))
    dy = max(top - y, 0.0, y - (top + size))
    return math.hypot(dx, dy)


@dataclass
class _CaseGeometry:
    case_id: str
    tool_mask: np.ndarray  # (H, W) bool -- union of every tool class present
    tip_points: tuple[tuple[float, float], ...]  # every tip instance, all tool classes


def _load_case_geometry(records: dict, cache: SemanticMaskCache, modality: str) -> dict[str, _CaseGeometry]:
    tool_indices = [
        cache.class_names.index(name) for name in TOOL_CLASS_NAMES if name in cache.class_names
    ]
    if not tool_indices:
        raise ValueError("semantic mask cache has none of the expected tool classes")
    case_index = {case_id: i for i, case_id in enumerate(cache.case_ids)}
    geometry: dict[str, _CaseGeometry] = {}
    for case_id, record in records.items():
        if case_id not in case_index:
            continue
        tip_points: list[tuple[float, float]] = []
        for entry in record["tools"].values():
            side = entry.get(modality)
            if side:
                tip_points.extend(tuple(map(float, point)) for point in (side.get("tip") or []))
        if not tip_points:
            continue
        mask = cache.masks[case_index[case_id]][tool_indices].max(axis=0) >= .5
        geometry[case_id] = _CaseGeometry(case_id=case_id, tool_mask=mask, tip_points=tuple(tip_points))
    return geometry


def _clip_top_left(center_y: float, center_x: float, size: int, height: int, width: int) -> tuple[int, int]:
    half = size / 2.0
    top = int(np.clip(round(center_y - half), 0, max(0, height - size)))
    left = int(np.clip(round(center_x - half), 0, max(0, width - size)))
    return top, left


def _sample_tip_crop(rng, geometry: _CaseGeometry, size: int, height: int, width: int, *, jitter_px: float):
    tip = geometry.tip_points[int(rng.integers(len(geometry.tip_points)))]
    offset = rng.uniform(-jitter_px, jitter_px, size=2)
    top, left = _clip_top_left(tip[1] + offset[1], tip[0] + offset[0], size, height, width)
    return top, left


def _sample_empty_crop(rng, geometry: _CaseGeometry, size: int, height: int, width: int, *, attempts: int = 50):
    for _ in range(attempts):
        top = int(rng.integers(0, max(1, height - size + 1)))
        left = int(rng.integers(0, max(1, width - size + 1)))
        if not geometry.tool_mask[top:top + size, left:left + size].any():
            return top, left
    return None


def _sample_shaft_crop(
    rng, geometry: _CaseGeometry, size: int, height: int, width: int, *,
    exclusion_radius_px: float, attempts: int = 50,
):
    tool_ys, tool_xs = np.nonzero(geometry.tool_mask)
    if tool_ys.size == 0:
        return None
    for _ in range(attempts):
        index = int(rng.integers(tool_ys.size))
        top, left = _clip_top_left(float(tool_ys[index]), float(tool_xs[index]), size, height, width)
        if not geometry.tool_mask[top:top + size, left:left + size].any():
            continue  # clipped near a border landed the window off the tool entirely
        if all(
            rectangle_distance_to_point(top, left, size, tip) >= exclusion_radius_px
            for tip in geometry.tip_points
        ):
            return top, left
    return None


def _load_cf_image(fido_dataset: FidoDataset, case_id: str) -> np.ndarray:
    scenario, frame_id = case_id.rsplit("_", 1)
    ref = FidoCaseRef(scenario=scenario, frame_id=frame_id, scenario_dir=fido_dataset.root / scenario)
    with Image.open(ref.microscope_path) as source:
        microscope = np.asarray(source.convert("RGB"), dtype=np.float32)
    return microscope.transpose(2, 0, 1) / 255.0


def _load_oct_image(fido_dataset: FidoDataset, projection_cache: Path, case_id: str) -> np.ndarray:
    scenario, frame_id = case_id.rsplit("_", 1)
    channel_names = tuple(spec.name for spec in OCT_PROJECTION_PRESETS["mean_std_max"])
    with np.load(projection_cache / scenario / f"{frame_id}.npz", allow_pickle=False) as archive:
        names = tuple(archive["projection_names"].tolist())
        stored = archive["projections"]
        channels = np.stack([stored[names.index(name)] for name in channel_names])
    return channels.astype(np.float32)


class _TipCropSource:
    """Shared image loading + geometry, used by both dataset classes below."""

    def __init__(
        self, raw_root: str | Path, records: dict, case_ids, semantic_mask_cache: str | Path, *,
        modality: str, projection_cache: str | Path | None = None,
    ) -> None:
        if modality not in ("cf", "oct"):
            raise ValueError("modality must be 'cf' or 'oct'")
        if modality == "oct" and projection_cache is None:
            raise ValueError("modality='oct' requires projection_cache")
        self.modality = modality
        self.raw_root = Path(raw_root)
        self.projection_cache = None if projection_cache is None else Path(projection_cache)
        self.fido_dataset = FidoDataset(self.raw_root)
        filename = "fundus_masks.npz" if modality == "cf" else "oct_masks.npz"
        cache = SemanticMaskCache.load(Path(semantic_mask_cache) / filename)
        self.geometry = _load_case_geometry(records, cache, modality)
        self.case_ids = [case_id for case_id in case_ids if case_id in self.geometry]
        if not self.case_ids:
            raise ValueError("no cases with recorded tips for this modality/split")

    def load_image(self, case_id: str) -> np.ndarray:
        if self.modality == "cf":
            return _load_cf_image(self.fido_dataset, case_id)
        return _load_oct_image(self.fido_dataset, self.projection_cache, case_id)


def _extract_sample(image: np.ndarray, mask: np.ndarray, top: int, left: int, size: int, presence: float) -> dict:
    image_crop = image[..., top:top + size, left:left + size]
    mask_crop = mask[top:top + size, left:left + size].astype(np.float32)[None]
    return {
        "input": torch.from_numpy(image_crop.copy()),
        "mask": torch.from_numpy(mask_crop.copy()),
        "valid": torch.ones_like(torch.from_numpy(mask_crop.copy())),
        "presence": torch.tensor(presence, dtype=torch.float32),
    }


class TipCropDataset(Dataset):
    """Stochastic training sampler -- ratio-weighted tip/empty/shaft draws,
    fresh jitter and case choice on every ``__getitem__`` call (an epoch is
    ``samples_per_epoch`` independent draws, not one pass over a fixed
    list)."""

    def __init__(
        self, raw_root: str | Path, records: dict, case_ids, semantic_mask_cache: str | Path, *,
        modality: str, crop_size: int, projection_cache: str | Path | None = None,
        samples_per_epoch: int | None = None, jitter_px: float = 90.0,
        exclusion_radius_px: float = 128.0, ratio: tuple[int, int, int] = (3, 1, 1), seed: int = 17,
    ) -> None:
        self._source = _TipCropSource(
            raw_root, records, case_ids, semantic_mask_cache,
            modality=modality, projection_cache=projection_cache,
        )
        self.crop_size = int(crop_size)
        self.jitter_px = float(jitter_px)
        self.exclusion_radius_px = float(exclusion_radius_px)
        self.ratio = tuple(ratio)
        self.samples_per_epoch = samples_per_epoch or len(self._source.case_ids) * sum(self.ratio)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pick_category(self) -> str:
        weights = np.array(self.ratio, dtype=np.float64)
        return self._rng.choice(
            [CATEGORY_TIP, CATEGORY_SHAFT, CATEGORY_EMPTY], p=weights / weights.sum(),
        )

    def __getitem__(self, _index: int) -> dict:
        case_id = self._source.case_ids[int(self._rng.integers(len(self._source.case_ids)))]
        geometry = self._source.geometry[case_id]
        image = self._source.load_image(case_id)
        height, width = image.shape[-2:]
        size = min(self.crop_size, height, width)
        category = self._pick_category()
        presence = 0.0
        position = None
        if category == CATEGORY_TIP:
            position = _sample_tip_crop(self._rng, geometry, size, height, width, jitter_px=self.jitter_px)
            presence = 1.0
        elif category == CATEGORY_SHAFT:
            position = _sample_shaft_crop(
                self._rng, geometry, size, height, width, exclusion_radius_px=self.exclusion_radius_px,
            )
        if position is None:
            # No valid shaft position (tool too short for the exclusion
            # radius) or an empty draw -- fall back to an empty crop rather
            # than force a degenerate sample.
            position = _sample_empty_crop(self._rng, geometry, size, height, width)
            category = CATEGORY_EMPTY
        if position is None:
            # Every empty attempt also failed (pathologically tool-filled
            # frame) -- last resort, use the frame's top-left corner as-is;
            # its true label still reflects whatever is actually there.
            position = (0, 0)
        top, left = position
        sample = _extract_sample(image, geometry.tool_mask, top, left, size, presence)
        sample["case_id"] = case_id
        sample["category"] = category
        return sample


class TipCropEvaluationDataset(Dataset):
    """Deterministic validation/test sampler -- one crop per category per
    ground-truth tip instance, computed once at construction with a fixed
    seed, not re-sampled per epoch/call. See module docstring."""

    def __init__(
        self, raw_root: str | Path, records: dict, case_ids, semantic_mask_cache: str | Path, *,
        modality: str, crop_size: int, projection_cache: str | Path | None = None,
        jitter_px: float = 90.0, exclusion_radius_px: float = 128.0, seed: int = 29,
    ) -> None:
        self._source = _TipCropSource(
            raw_root, records, case_ids, semantic_mask_cache,
            modality=modality, projection_cache=projection_cache,
        )
        self.crop_size = int(crop_size)
        rng = np.random.default_rng(seed)
        self._plan: list[tuple[str, str, int, int, int, float]] = []
        for case_id in self._source.case_ids:
            geometry = self._source.geometry[case_id]
            # Image shape is fixed per modality (CF 1024x1024, OCT
            # projection shape) -- load once here just to size the crop
            # correctly without assuming a hardcoded shape.
            height, width = self._source.load_image(case_id).shape[-2:]
            size = min(self.crop_size, height, width)
            for tip_index in range(len(geometry.tip_points)):
                tip_position = _sample_tip_crop(
                    rng, _CaseGeometry(case_id, geometry.tool_mask, (geometry.tip_points[tip_index],)),
                    size, height, width, jitter_px=jitter_px,
                )
                self._plan.append((case_id, CATEGORY_TIP, *tip_position, size, 1.0))
                shaft_position = _sample_shaft_crop(
                    rng, geometry, size, height, width, exclusion_radius_px=exclusion_radius_px,
                )
                if shaft_position is not None:
                    self._plan.append((case_id, CATEGORY_SHAFT, *shaft_position, size, 0.0))
                empty_position = _sample_empty_crop(rng, geometry, size, height, width)
                if empty_position is not None:
                    self._plan.append((case_id, CATEGORY_EMPTY, *empty_position, size, 0.0))
        if not self._plan:
            raise ValueError("no evaluation crops could be generated for this split")

    def __len__(self) -> int:
        return len(self._plan)

    def __getitem__(self, index: int) -> dict:
        case_id, category, top, left, size, presence = self._plan[index]
        image = self._source.load_image(case_id)
        geometry = self._source.geometry[case_id]
        sample = _extract_sample(image, geometry.tool_mask, top, left, size, presence)
        sample["case_id"] = case_id
        sample["category"] = category
        return sample
