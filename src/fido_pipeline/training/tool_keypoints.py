"""Dataset and target rendering for tip/junction keypoint detection.

Consumes the cache built by ``scripts/extract_tool_keypoints.py``
(``data/processed/tool_keypoints_v1/tool_keypoints.jsonl``): per-case,
per-tool-class CF ground-truth and OCT-projected tip/junction points.
Every tool instance visible in a frame is merged into two class-agnostic
heatmap channels (tip, junction) -- see that script's module docstring for
the full rationale (unified tip channel with 1-2 blobs, no left/right
identity; entry/"Start" deliberately not modeled here at all).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from fido_pipeline.data.fido_dataset import FidoCaseRef, FidoDataset

from .datasets import OCT_PROJECTION_PRESETS
from .semantic_mask_cache import SemanticMaskCache

TIP_CHANNEL = 0
JUNCTION_CHANNEL = 1
HEATMAP_CHANNELS = 2
CHANNEL_NAMES = ("tip", "junction")
# Matches extract_tool_keypoints.TOOL_CLASSES and
# TipJunctionSegmentationConvNeXtUNet.SEGMENTATION_CLASSES.
SEGMENTATION_CLASSES = ("forceps", "cannula")


def load_tool_keypoint_records(path: str | Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records[row["case_id"]] = row
    return records


def render_gaussian_heatmap(points, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Elementwise MAX (not sum) of one Gaussian per point, so two nearby
    instances don't double up intensity where their Gaussians overlap."""
    height, width = shape
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not points:
        return heatmap
    ys, xs = np.mgrid[0:height, 0:width]
    for x, y in points:
        gaussian = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2.0 * sigma ** 2))
        heatmap = np.maximum(heatmap, gaussian.astype(np.float32))
    return heatmap


def render_awing_weight_map(
    heatmap: np.ndarray, *, dilation_px: int = 3, threshold: float = 0.2, weight: float = 10.0,
) -> np.ndarray:
    """Adaptive Wing Loss's Weighted Loss Map (Wang et al., ICCV 2019,
    "Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression"):
    a small dilated region around each ground-truth peak gets ``weight``x
    the loss, everywhere else gets 1x. Purpose-built for exactly this
    problem -- sparse heatmap regression needing sub-pixel precision -- as
    opposed to CornerNet/CenterNet's crowded-object-detection setting.
    """
    if heatmap.max() == 0:
        return np.ones_like(heatmap, dtype=np.float32)
    kernel = np.ones((dilation_px, dilation_px), np.uint8)
    dilated = cv2.dilate(heatmap, kernel)
    return (dilated >= threshold).astype(np.float32) * weight + 1.0


def build_target(tool_entries: dict[str, dict], shape: tuple[int, int], sigma: float):
    """tool_entries: {tool_class: {'tip': [[x,y],...], 'junction': [x,y]|None}}
    -- one modality's worth of a case's tools (already filtered to the tools
    present in that modality). Returns (heatmap[2,H,W], presence[2],
    awing_weight[2,H,W]), all float32."""
    tip_points: list = []
    junction_points: list = []
    for entry in tool_entries.values():
        tip_points.extend(entry.get("tip") or [])
        if entry.get("junction") is not None:
            junction_points.append(entry["junction"])
    tip_heatmap = render_gaussian_heatmap(tip_points, shape, sigma)
    junction_heatmap = render_gaussian_heatmap(junction_points, shape, sigma)
    heatmap = np.stack([tip_heatmap, junction_heatmap], axis=0).astype(np.float32)
    presence = np.array([len(tip_points) > 0, len(junction_points) > 0], dtype=np.float32)
    awing_weight = np.stack([
        render_awing_weight_map(tip_heatmap),
        render_awing_weight_map(junction_heatmap),
    ], axis=0).astype(np.float32)
    return heatmap, presence, awing_weight


class ToolKeypointDataset(Dataset):
    """CF or OCT tip/junction heatmap targets.

    Only cases with at least one tool's keypoints recorded for the
    requested modality are included -- a tool-free frame doesn't teach the
    presence head anything a tool-present-but-this-role-absent frame
    doesn't already teach, and including every frame in the raw dataset
    would both bloat epoch time and skew the presence base rate for no
    benefit.

    Deliberately never calls ``FidoDataset.load()``, which unconditionally
    reads (and requires) the full raw OCT volume even for a CF-only sample:
    on the remote cluster, raw OCT volumes are pruned once
    ``oct_projections_mean_std_max`` is built (see
    ``scripts/cache_oct_projections_and_prune.py``), so that path raises for
    every case. CF reads only ``Stereo Left/<frame>/microscope.png``; OCT
    reads the precomputed mean/std/max projection cache directly (verified
    numerically identical to a live ``ProjectionGenerator`` run, no flip
    involved -- both share the same native, unflipped orientation as the
    tip/junction coordinates in ``tool_keypoints.jsonl``).
    """

    OCT_CHANNEL_NAMES = tuple(spec.name for spec in OCT_PROJECTION_PRESETS["mean_std_max"])

    def __init__(
        self, raw_root: str | Path, records: dict[str, dict], case_ids,
        *, modality: str, sigma: float, projection_cache: str | Path | None = None,
        semantic_mask_cache: str | Path | None = None, input_source: str = "image",
        predicted_mask_cache: str | Path | None = None, predicted_mask_probability: float = 0.0,
    ) -> None:
        if modality not in ("cf", "oct"):
            raise ValueError("modality must be 'cf' or 'oct'")
        if input_source not in ("image", "mask"):
            raise ValueError("input_source must be 'image' or 'mask'")
        if input_source == "image" and modality == "oct" and projection_cache is None:
            raise ValueError("modality='oct', input_source='image' requires projection_cache")
        if input_source == "mask" and semantic_mask_cache is None:
            raise ValueError("input_source='mask' requires semantic_mask_cache")
        if predicted_mask_cache is not None and input_source != "mask":
            raise ValueError("predicted_mask_cache only applies when input_source='mask'")
        if not 0.0 <= predicted_mask_probability <= 1.0:
            raise ValueError("predicted_mask_probability must be in [0, 1]")
        self.raw_root = Path(raw_root)
        self.modality = modality
        self.input_source = input_source
        self.sigma = float(sigma)
        self.records = records
        self.projection_cache = None if projection_cache is None else Path(projection_cache)
        self.fido_dataset = FidoDataset(self.raw_root)
        self.predicted_mask_probability = float(predicted_mask_probability)

        def load_segmentation_cache(root: str | Path):
            filename = "fundus_masks.npz" if modality == "cf" else "oct_masks.npz"
            cache = SemanticMaskCache.load(Path(root) / filename)
            missing = [name for name in SEGMENTATION_CLASSES if name not in cache.class_names]
            if missing:
                raise ValueError(f"{root} is missing classes: {missing}")
            index = {cid: i for i, cid in enumerate(cache.case_ids)}
            class_indices = [cache.class_names.index(name) for name in SEGMENTATION_CLASSES]
            return index, class_indices, cache.masks

        self._segmentation_index: dict[str, int] | None = None
        self._segmentation_masks = None
        self._segmentation_class_indices: list[int] | None = None
        if semantic_mask_cache is not None:
            self._segmentation_index, self._segmentation_class_indices, self._segmentation_masks = (
                load_segmentation_cache(semantic_mask_cache)
            )

        # Optional second (predicted) cache -- same GT-vs-predicted mixing
        # this whole mask-input redesign exists to close: training only on
        # clean GT masks never shows the model the noisier masks it will
        # actually be fed at deployment. `predicted_mask_probability` decides,
        # per __getitem__ call, which source a given draw uses; presence/
        # heatmap targets always come from tool_keypoints_v1 either way, only
        # the input mask itself changes.
        self._predicted_segmentation_index: dict[str, int] | None = None
        self._predicted_segmentation_masks = None
        self._predicted_segmentation_class_indices: list[int] | None = None
        if predicted_mask_cache is not None:
            (
                self._predicted_segmentation_index, self._predicted_segmentation_class_indices,
                self._predicted_segmentation_masks,
            ) = load_segmentation_cache(predicted_mask_cache)

        candidate_ids = [
            case_id for case_id in case_ids
            if case_id in records
            and any(modality in sides for sides in records[case_id]["tools"].values())
            and (self._segmentation_index is None or case_id in self._segmentation_index)
            and (self._predicted_segmentation_index is None or case_id in self._predicted_segmentation_index)
        ]
        self.case_ids = (
            candidate_ids if self.input_source == "mask"
            else [case_id for case_id in candidate_ids if self._input_path(case_id).is_file()]
        )

    def __len__(self) -> int:
        return len(self.case_ids)

    def _ref(self, case_id: str) -> FidoCaseRef:
        scenario, frame_id = case_id.rsplit("_", 1)
        return FidoCaseRef(scenario=scenario, frame_id=frame_id, scenario_dir=self.fido_dataset.root / scenario)

    def _input_path(self, case_id: str) -> Path:
        ref = self._ref(case_id)
        if self.modality == "cf":
            return ref.microscope_path
        return self.projection_cache / ref.scenario / f"{ref.frame_id}.npz"

    def _load_cf(self, case_id: str) -> np.ndarray:
        with Image.open(self._input_path(case_id)) as source:
            microscope = np.asarray(source.convert("RGB"), dtype=np.float32)
        return microscope.transpose(2, 0, 1) / 255.0

    def _load_oct(self, case_id: str) -> np.ndarray:
        with np.load(self._input_path(case_id), allow_pickle=False) as archive:
            names = tuple(archive["projection_names"].tolist())
            stored = archive["projections"]
            channels = np.stack([stored[names.index(name)] for name in self.OCT_CHANNEL_NAMES])
        # No flip here: tool_keypoints.jsonl's OCT coordinates are produced by
        # extract_tool_keypoints.py's cf_to_oct_homography, which now lands
        # directly in this cache's raw-scan pixel convention (fixed at the
        # source -- see that function's docstring for the root cause: the
        # ground-truth homography's own coordinate convention needs an
        # explicit second mirror to reach raw-scan pixels, exactly like
        # OCTTargetGenerator(horizontal_mirror=True) already applies for
        # segmentation masks).
        return channels.astype(np.float32)

    def _load_segmentation(self, case_id: str, *, predicted: bool = False) -> np.ndarray:
        index_map = self._predicted_segmentation_index if predicted else self._segmentation_index
        masks = self._predicted_segmentation_masks if predicted else self._segmentation_masks
        class_indices = self._predicted_segmentation_class_indices if predicted else self._segmentation_class_indices
        mask = masks[index_map[case_id]][class_indices]
        return mask.astype(np.float32)

    def _load_mask_input(self, case_id: str) -> np.ndarray:
        """(forceps, cannula, union) -- a 3rd "any tool" channel so this
        slots into the same 3-channel ConvNeXt stem as the photometric
        input, with no architecture changes needed.

        Draws from the predicted-mask cache with probability
        ``predicted_mask_probability`` (0.0 by default -- pure GT, exactly
        the prior behavior) when one was configured, else always GT."""
        use_predicted = (
            self._predicted_segmentation_index is not None
            and np.random.random() < self.predicted_mask_probability
        )
        per_class = self._load_segmentation(case_id, predicted=use_predicted)
        union = per_class.max(axis=0, keepdims=True)
        return np.concatenate([per_class, union], axis=0)

    def __getitem__(self, index: int) -> dict:
        case_id = self.case_ids[index]
        record = self.records[case_id]
        if self.input_source == "mask":
            image = self._load_mask_input(case_id)
        else:
            image = self._load_cf(case_id) if self.modality == "cf" else self._load_oct(case_id)

        shape = image.shape[-2:]
        tool_entries = {
            tool_class: sides[self.modality]
            for tool_class, sides in record["tools"].items()
            if self.modality in sides
        }
        heatmap, presence, awing_weight = build_target(tool_entries, shape, self.sigma)
        valid = np.ones((1, *shape), dtype=np.float32)

        sample = {
            "input": torch.from_numpy(image),
            "target": torch.from_numpy(heatmap),
            "valid": torch.from_numpy(valid),
            "presence": torch.from_numpy(presence),
            "awing_weight": torch.from_numpy(awing_weight),
            "case_id": case_id,
            "scenario": record["scenario"],
        }
        if self._segmentation_index is not None:
            sample["segmentation"] = torch.from_numpy(self._load_segmentation(case_id))
        return sample
