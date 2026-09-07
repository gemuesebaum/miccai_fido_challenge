"""CF tip/junction keypoint DETECTION crop sampling (sliding-window model).

Unlike ``TipCropDataset`` (which refines an already-known tip location into
a higher-resolution mask), this trains the detector itself on crops so it
sees a genuinely higher effective resolution than the current full-1024x1024
CF keypoint model does -- see ``scripts/train_tip_detection_crops.py``'s
module docstring for the full motivation. Because the detector has no known
tip to anchor on at inference time, inference over a full frame has to be
a real sliding window (tile the frame, run each crop, stitch heatmaps back
into full-frame coordinates via elementwise max, then peak-find) --
``sliding_window_heatmap`` below implements the tile/run/stitch part; the
final peak-find + presence gating stays a caller concern (matches every
other tip/junction model's inference convention in this project, e.g.
notebooks 31/36/38's identical ``peak_local_max`` + presence-threshold
pattern).

Four crop categories per case (weighted by ``ratio``, default 3:1:1:1):

- **tip**: centered (jittered) on a real forceps/cannula tip -- the
  positive signal.
- **shaft**: forceps/cannula body present, the crop window just does not
  contain a tip point (no extra margin -- a tip cut off right at the
  boundary, half in frame, is a deliberately included, harder negative:
  "not every tool pixel is a tip.")
- **endoilluminator**: centered on endoilluminator ONLY (no forceps/cannula
  overlap) when present in the case, else falls back to another random
  non-tip crop. Endoilluminator is thin and elongated like the tools we
  actually care about, so this is the deliberate hard negative that teaches
  "tool-shaped, still say no" -- present in 1039/1214 cases (86%), so the
  fallback is rare in practice.
- **background**: no tool (forceps/endoilluminator/cannula) at all.

The (tip, junction) heatmap/presence/awing-weight target is rendered
directly in crop-local coordinates (GT points shifted by the crop's own
top-left corner before rendering), so points genuinely outside the crop
just don't show up -- no separate masking needed, and presence is derived
from whether the shifted point actually lands inside the crop bounds, not
assumed from the category (large jitter can, rarely, push the anchor tip
just outside its own crop).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .tip_crop_dataset import _clip_top_left, _load_cf_image, rectangle_distance_to_point
from .tool_keypoints import render_awing_weight_map, render_gaussian_heatmap

from fido_pipeline.data.fido_dataset import FidoDataset

TOOL_CLASS_NAMES = ("forceps", "cannula")
CATEGORY_TIP, CATEGORY_SHAFT, CATEGORY_ENDOILLUMINATOR, CATEGORY_BACKGROUND = (
    "tip", "shaft", "endoilluminator", "background",
)


@dataclass
class _CaseGeometry:
    case_id: str
    tool_mask: np.ndarray               # (H, W) bool -- forceps | cannula union
    any_tool_mask: np.ndarray           # (H, W) bool -- forceps | endoilluminator | cannula union
    endoilluminator_only_mask: np.ndarray  # (H, W) bool -- endoilluminator AND NOT (forceps | cannula)
    tip_points: tuple[tuple[float, float], ...]  # every tip instance, forceps + cannula, this case
    junction_point: tuple[float, float] | None  # forceps pivot, when present in this case


class _LazyMaskReader:
    """Per-case bit-unpacking straight out of the packed archive.

    ``SemanticMaskCache.load`` unpacks all 1214 cases at once (~6.4GB for
    fundus_masks.npz) regardless of how many are actually needed -- fine at
    training scale on a beefy remote box, but this dataset is also
    constructed for small ad-hoc case lists (notebook QA, tests), where that
    eager unpack is pure waste and, combined with anything else already
    resident, a real OOM risk. This keeps ``masks_packed`` in its packed
    (~795MB) form and unpacks only the one case actually requested.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.width = int(data["original_width"])
            self.case_index = {cid: i for i, cid in enumerate(map(str, data["case_ids"]))}
            self.class_names = tuple(map(str, data["class_names"]))
            self.masks_packed = data["masks_packed"]  # stays packed; np.load already loaded this array eagerly

    def case_masks(self, case_id: str) -> np.ndarray:
        index = self.case_index[case_id]
        return np.unpackbits(
            self.masks_packed[index], axis=-1, count=self.width, bitorder="little",
        ).astype(bool)


def _load_case_geometry(records: dict, case_ids, cache: _LazyMaskReader) -> dict[str, _CaseGeometry]:
    tool_indices = [cache.class_names.index(name) for name in TOOL_CLASS_NAMES]
    endoilluminator_index = cache.class_names.index("endoilluminator")
    geometry: dict[str, _CaseGeometry] = {}
    for case_id in case_ids:
        record = records.get(case_id)
        if record is None or case_id not in cache.case_index:
            continue
        tip_points: list[tuple[float, float]] = []
        junction_point = None
        for entry in record["tools"].values():
            side = entry.get("cf")
            if side:
                tip_points.extend(tuple(map(float, point)) for point in (side.get("tip") or []))
                if side.get("junction") is not None:
                    junction_point = tuple(map(float, side["junction"]))
        if not tip_points:
            continue
        masks = cache.case_masks(case_id)
        tool_mask = masks[tool_indices].max(axis=0)
        endoilluminator_mask = masks[endoilluminator_index]
        geometry[case_id] = _CaseGeometry(
            case_id=case_id,
            tool_mask=tool_mask,
            any_tool_mask=tool_mask | endoilluminator_mask,
            endoilluminator_only_mask=endoilluminator_mask & ~tool_mask,
            tip_points=tuple(tip_points),
            junction_point=junction_point,
        )
    return geometry


def _sample_tip_crop(rng, geometry: _CaseGeometry, size: int, height: int, width: int, *, jitter_px: float):
    tip = geometry.tip_points[int(rng.integers(len(geometry.tip_points)))]
    offset = rng.uniform(-jitter_px, jitter_px, size=2)
    return _clip_top_left(tip[1] + offset[1], tip[0] + offset[0], size, height, width)


def _sample_mask_crop(rng, mask: np.ndarray, size: int, height: int, width: int, *, attempts: int = 50):
    """A crop window centered (with a small random offset) on a random
    foreground pixel of ``mask``, or None if ``mask`` has no foreground."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    for _ in range(attempts):
        index = int(rng.integers(ys.size))
        offset = rng.uniform(-size / 6, size / 6, size=2)
        top, left = _clip_top_left(float(ys[index]) + offset[1], float(xs[index]) + offset[0], size, height, width)
        if mask[top:top + size, left:left + size].any():
            return top, left
    return None


def _sample_shaft_crop(
    rng, geometry: _CaseGeometry, size: int, height: int, width: int, *,
    exclusion_radius_px: float = 0.0, attempts: int = 50,
):
    """A tool-body crop whose window contains no tip AND no junction point.

    ``exclusion_radius_px=0`` (the default) means exactly "does not
    contain the point", not "keeps some margin from it" -- a crop that cuts
    the tool off right at the tip (a half-visible tip at the boundary) is
    a deliberately included, harder negative: the model should learn that
    seeing part of a tool is not itself grounds to fire, only the actual
    tip/junction landing inside the window is. A positive value still works
    if a real margin is ever wanted, but strict containment is the intended
    default. ``rectangle_distance_to_point`` returns exactly 0 when the
    point is inside the rectangle, so this must compare with ``>``, not
    ``>=`` -- at radius 0, ``>= 0`` would be trivially true everywhere and
    exclude nothing.

    Junction is excluded here too (not just tips): without this, a shaft
    crop can legitimately contain the forceps junction while correctly
    excluding both tips, which is a real positive example for the junction
    head, not the clean negative "shaft" is supposed to be.
    """
    points = list(geometry.tip_points)
    if geometry.junction_point is not None:
        points.append(geometry.junction_point)
    tool_ys, tool_xs = np.nonzero(geometry.tool_mask)
    if tool_ys.size == 0:
        return None
    for _ in range(attempts):
        index = int(rng.integers(tool_ys.size))
        top, left = _clip_top_left(float(tool_ys[index]), float(tool_xs[index]), size, height, width)
        if not geometry.tool_mask[top:top + size, left:left + size].any():
            continue  # clipped near a border landed the window off the tool entirely
        if all(
            rectangle_distance_to_point(top, left, size, point) > exclusion_radius_px
            for point in points
        ):
            return top, left
    return None


def _sample_background_crop(rng, geometry: _CaseGeometry, size: int, height: int, width: int, *, attempts: int = 50):
    for _ in range(attempts):
        top = int(rng.integers(0, max(1, height - size + 1)))
        left = int(rng.integers(0, max(1, width - size + 1)))
        if not geometry.any_tool_mask[top:top + size, left:left + size].any():
            return top, left
    return None


def _crop_target(tip_points, junction_point, top: int, left: int, size: int, sigma: float):
    """Render the (tip, junction) heatmap/presence/awing-weight target in
    crop-local coordinates. Points outside [0, size) still get rendered
    (their Gaussian just doesn't show up in-frame) -- only presence checks
    the bound, so a point just outside the crop correctly reports absent."""
    shifted_tips = [(x - left, y - top) for x, y in tip_points]
    tip_heatmap = render_gaussian_heatmap(shifted_tips, (size, size), sigma)
    tip_presence = any(0 <= x < size and 0 <= y < size for x, y in shifted_tips)

    shifted_junction = None
    junction_presence = False
    if junction_point is not None:
        shifted_junction = (junction_point[0] - left, junction_point[1] - top)
        junction_presence = 0 <= shifted_junction[0] < size and 0 <= shifted_junction[1] < size
    junction_heatmap = render_gaussian_heatmap(
        [shifted_junction] if shifted_junction is not None else [], (size, size), sigma,
    )

    heatmap = np.stack([tip_heatmap, junction_heatmap], axis=0).astype(np.float32)
    presence = np.array([tip_presence, junction_presence], dtype=np.float32)
    awing_weight = np.stack([
        render_awing_weight_map(tip_heatmap), render_awing_weight_map(junction_heatmap),
    ], axis=0).astype(np.float32)
    return heatmap, presence, awing_weight


class TipDetectionCropDataset(Dataset):
    def __init__(
        self, raw_root: str | Path, records: dict, case_ids, semantic_mask_cache: str | Path, *,
        crop_size: int = 512, sigma: float = 6.0, samples_per_epoch: int | None = None,
        jitter_px: float = 90.0, exclusion_radius_px: float = 0.0,
        ratio: tuple[int, int, int, int] = (3, 1, 1, 1), seed: int = 17,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.records = records
        self.fido_dataset = FidoDataset(self.raw_root)
        cache = _LazyMaskReader(Path(semantic_mask_cache) / "fundus_masks.npz")
        self.geometry = _load_case_geometry(records, case_ids, cache)
        self.case_ids = [case_id for case_id in case_ids if case_id in self.geometry]
        if not self.case_ids:
            raise ValueError("no cases with recorded CF tips for this split")
        self.crop_size = int(crop_size)
        self.sigma = float(sigma)
        self.jitter_px = float(jitter_px)
        self.exclusion_radius_px = float(exclusion_radius_px)
        self.ratio = tuple(ratio)
        self.samples_per_epoch = samples_per_epoch or len(self.case_ids) * sum(self.ratio)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pick_category(self) -> str:
        weights = np.array(self.ratio, dtype=np.float64)
        return self._rng.choice(
            [CATEGORY_TIP, CATEGORY_SHAFT, CATEGORY_ENDOILLUMINATOR, CATEGORY_BACKGROUND],
            p=weights / weights.sum(),
        )

    def __getitem__(self, _index: int) -> dict:
        case_id = self.case_ids[int(self._rng.integers(len(self.case_ids)))]
        geometry = self.geometry[case_id]
        image = _load_cf_image(self.fido_dataset, case_id)
        height, width = image.shape[-2:]
        size = min(self.crop_size, height, width)
        category = self._pick_category()

        position = None
        if category == CATEGORY_TIP:
            position = _sample_tip_crop(self._rng, geometry, size, height, width, jitter_px=self.jitter_px)
        elif category == CATEGORY_SHAFT:
            position = _sample_shaft_crop(
                self._rng, geometry, size, height, width, exclusion_radius_px=self.exclusion_radius_px,
            )
        elif category == CATEGORY_ENDOILLUMINATOR:
            position = _sample_mask_crop(self._rng, geometry.endoilluminator_only_mask, size, height, width)
        if position is None:
            # No valid position for the drawn category (tool too short for
            # the exclusion radius, or this case has no endoilluminator) --
            # fall back to background rather than force a degenerate sample.
            position = _sample_background_crop(self._rng, geometry, size, height, width)
            category = CATEGORY_BACKGROUND
        if position is None:
            position = (0, 0)  # every background attempt also failed -- pathologically tool-filled frame

        top, left = position
        heatmap, presence, awing_weight = _crop_target(
            list(geometry.tip_points), geometry.junction_point, top, left, size, self.sigma,
        )
        image_crop = image[..., top:top + size, left:left + size]
        valid = np.ones((1, size, size), dtype=np.float32)

        return {
            "input": torch.from_numpy(np.ascontiguousarray(image_crop)),
            "target": torch.from_numpy(heatmap),
            "valid": torch.from_numpy(valid),
            "presence": torch.from_numpy(presence),
            "awing_weight": torch.from_numpy(awing_weight),
            "case_id": case_id,
            "category": category,
            "top": top, "left": left, "size": size,
        }


class TipDetectionCropEvaluationDataset(Dataset):
    """Deterministic validation/test sampler -- one crop per category per
    case (tip category: one per ground-truth tip instance), computed once
    at construction with a fixed seed, not re-sampled per epoch/call.

    ``TipDetectionCropDataset.__getitem__`` ignores its index and draws a
    fresh random case+category every call (needed for training diversity),
    so a validation/test pass built from it would silently see different
    crops each epoch -- making the validation-loss curve incomparable
    across epochs and any early-stopping/checkpoint decision built on it
    meaningless. This precomputes one fixed plan instead, exactly the same
    fix ``TipCropEvaluationDataset`` already applies for the crop-refinement
    dataset.
    """

    def __init__(
        self, raw_root: str | Path, records: dict, case_ids, semantic_mask_cache: str | Path, *,
        crop_size: int = 512, sigma: float = 6.0, exclusion_radius_px: float = 0.0, seed: int = 29,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.records = records
        self.fido_dataset = FidoDataset(self.raw_root)
        cache = _LazyMaskReader(Path(semantic_mask_cache) / "fundus_masks.npz")
        self.geometry = _load_case_geometry(records, case_ids, cache)
        self.crop_size = int(crop_size)
        self.sigma = float(sigma)

        rng = np.random.default_rng(seed)
        self._plan: list[tuple[str, str, int, int, int]] = []
        for case_id in case_ids:
            geometry = self.geometry.get(case_id)
            if geometry is None:
                continue
            height, width = _load_cf_image(self.fido_dataset, case_id).shape[-2:]
            size = min(self.crop_size, height, width)
            for _ in geometry.tip_points:
                position = _sample_tip_crop(rng, geometry, size, height, width, jitter_px=0.0)
                self._plan.append((case_id, CATEGORY_TIP, *position, size))
            shaft_position = _sample_shaft_crop(
                rng, geometry, size, height, width, exclusion_radius_px=exclusion_radius_px,
            )
            if shaft_position is not None:
                self._plan.append((case_id, CATEGORY_SHAFT, *shaft_position, size))
            endoilluminator_position = _sample_mask_crop(
                rng, geometry.endoilluminator_only_mask, size, height, width,
            )
            if endoilluminator_position is not None:
                self._plan.append((case_id, CATEGORY_ENDOILLUMINATOR, *endoilluminator_position, size))
            background_position = _sample_background_crop(rng, geometry, size, height, width)
            if background_position is not None:
                self._plan.append((case_id, CATEGORY_BACKGROUND, *background_position, size))
        if not self._plan:
            raise ValueError("no evaluation crops could be generated for this split")

    def __len__(self) -> int:
        return len(self._plan)

    def __getitem__(self, index: int) -> dict:
        case_id, category, top, left, size = self._plan[index]
        geometry = self.geometry[case_id]
        image = _load_cf_image(self.fido_dataset, case_id)
        heatmap, presence, awing_weight = _crop_target(
            list(geometry.tip_points), geometry.junction_point, top, left, size, self.sigma,
        )
        image_crop = image[..., top:top + size, left:left + size]
        valid = np.ones((1, size, size), dtype=np.float32)
        return {
            "input": torch.from_numpy(np.ascontiguousarray(image_crop)),
            "target": torch.from_numpy(heatmap),
            "valid": torch.from_numpy(valid),
            "presence": torch.from_numpy(presence),
            "awing_weight": torch.from_numpy(awing_weight),
            "case_id": case_id,
            "category": category,
            "top": top, "left": left, "size": size,
        }


def _tile_positions(dimension: int, size: int, stride: int) -> list[int]:
    """Grid positions along one axis covering ``[0, dimension)`` with
    ``size``-wide windows every ``stride`` pixels, plus one final window
    flush with the far edge so the last few pixels are never left
    uncovered by a stride that doesn't evenly divide ``dimension - size``."""
    if dimension <= size:
        return [0]
    positions = list(range(0, dimension - size + 1, stride))
    if positions[-1] != dimension - size:
        positions.append(dimension - size)
    return positions


@torch.no_grad()
def sliding_window_heatmap(
    model: torch.nn.Module, image: np.ndarray, device: torch.device, *,
    crop_size: int, stride: int | None = None, presence_threshold: float = 0.5, batch_size: int = 16,
) -> np.ndarray:
    """Tile a full-frame CF image into overlapping ``crop_size`` windows,
    run the crop-based detector on each, and stitch the per-channel
    (tip, junction) heatmaps back into full-frame coordinates via
    elementwise max -- the missing piece flagged in this module's and
    ``scripts/train_tip_detection_crops.py``'s docstrings ("no known tip to
    anchor a crop on at inference time" is exactly why this has to tile the
    whole frame rather than crop once).

    A tile only contributes its heatmap where that same tile's own
    presence head agrees the keypoint is actually in-frame (sub-threshold
    tiles contribute zero) -- the same presence-gating convention every
    other tip/junction model's inference code in this project already
    uses (see notebooks 31/36/38), just applied per-tile before the merge
    instead of once on a single crop. Peak-finding on the returned merged
    heatmap is left to the caller (same reason).

    ``stride`` defaults to half ``crop_size`` (50% overlap) -- small enough
    that a tip anywhere in the frame lands comfortably away from at least
    one tile's border, without so many tiles that CPU inference on a full
    1024x1024 frame becomes slow.
    """
    channels, height, width = image.shape
    size = min(crop_size, height, width)
    stride = stride or max(1, size // 2)
    tops = _tile_positions(height, size, stride)
    lefts = _tile_positions(width, size, stride)
    positions = [(top, left) for top in tops for left in lefts]

    merged_heatmap = np.zeros((2, height, width), dtype=np.float32)
    for start in range(0, len(positions), batch_size):
        batch_positions = positions[start:start + batch_size]
        crops = np.stack([
            image[:, top:top + size, left:left + size] for top, left in batch_positions
        ]).astype(np.float32)
        input_tensor = torch.from_numpy(crops).to(device)
        heatmap_logits, presence_logits = model(input_tensor)
        heatmap = torch.sigmoid(heatmap_logits).cpu().numpy()
        presence = torch.sigmoid(presence_logits).cpu().numpy()
        gated = heatmap * (presence[:, :, None, None] >= presence_threshold)
        for (top, left), tile_heatmap in zip(batch_positions, gated):
            window = merged_heatmap[:, top:top + size, left:left + size]
            np.maximum(window, tile_heatmap, out=window)
    return merged_heatmap
