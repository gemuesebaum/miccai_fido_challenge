"""CF (image-input) and OCT (mask-input) tip/junction keypoint extraction.

Both share the same peak-extraction convention already used throughout
this project's own analysis notebooks (31/36/38): sigmoid the heatmap,
``peak_local_max`` per channel gated by that channel's own presence-head
probability -- factored out once here (``_extract_candidates``) instead of
duplicated per extractor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from skimage.feature import peak_local_max

from .baseclass import KeypointExtractor
from .results import KeypointResult

PRESENCE_THRESHOLD = 0.5
HEATMAP_THRESHOLD = 0.1  # heuristic default, not tuned -- see notebooks 31/36/38's identical note


def _extract_candidates(
    heatmap: np.ndarray, presence: np.ndarray, channel_names: tuple[str, ...], *,
    presence_threshold: float = PRESENCE_THRESHOLD, heatmap_threshold: float = HEATMAP_THRESHOLD,
    max_candidates: dict[str, int] | None = None,
) -> dict[str, list[np.ndarray]]:
    max_candidates = max_candidates or {}
    candidates: dict[str, list[np.ndarray]] = {}
    for index, name in enumerate(channel_names):
        if presence[index] < presence_threshold:
            candidates[name] = []
            continue
        coords = peak_local_max(
            heatmap[index], min_distance=5, threshold_abs=heatmap_threshold,
            num_peaks=max_candidates.get(name, 2),
        )
        candidates[name] = [np.array([float(x), float(y)]) for y, x in coords]
    return candidates


def _load_model(run_dir: Path, model_cls, device: torch.device, *, backbone: str = "tiny"):
    model = model_cls(pretrained=False, backbone=backbone).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    return model


@dataclass(slots=True)
class ImageKeypointExtractor(KeypointExtractor):
    """CF: ``tool_keypoints_02__cf``-style model, fed the raw photometric image directly."""

    model: object
    device: torch.device
    channel_names: tuple[str, ...] = ("tip", "junction")
    max_candidates: dict[str, int] = field(default_factory=lambda: {"tip": 2, "junction": 1})

    @classmethod
    def build(cls, run_dir: Path, model_cls, device: torch.device, *, backbone: str = "tiny") -> "ImageKeypointExtractor":
        return cls(model=_load_model(run_dir, model_cls, device, backbone=backbone), device=device)

    def extract(self, image: np.ndarray) -> KeypointResult:
        """``image``: (3, H, W) float32 in [0, 1] -- same normalization ``ToolKeypointDataset._load_cf`` uses."""
        input_tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            heatmap_logits, presence_logits = self.model(input_tensor)
            heatmap = torch.sigmoid(heatmap_logits)[0].cpu().numpy()
            presence = torch.sigmoid(presence_logits)[0].cpu().numpy()
        candidates = _extract_candidates(heatmap, presence, self.channel_names, max_candidates=self.max_candidates)
        return KeypointResult(heatmap=heatmap, presence=presence, channel_names=self.channel_names, candidates=candidates)


@dataclass(slots=True)
class MaskKeypointExtractor(KeypointExtractor):
    """OCT: mask-input model (``mask_tip_keypoints_02__oct_*``), fed the
    (forceps, cannula, union) 3-channel mask this whole redesign trains on
    (see ``scripts/train_mask_tip_keypoints.py``) -- not the raw OCT image."""

    model: object
    device: torch.device
    channel_names: tuple[str, ...]
    max_candidates: dict[str, int] = field(default_factory=lambda: {"tip": 2, "junction": 1})

    @classmethod
    def build(
        cls, run_dir: Path, model_cls, device: torch.device, *,
        channel_names: tuple[str, ...], backbone: str = "tiny",
    ) -> "MaskKeypointExtractor":
        return cls(
            model=_load_model(run_dir, model_cls, device, backbone=backbone),
            device=device, channel_names=channel_names,
        )

    def extract(self, forceps_mask: np.ndarray, cannula_mask: np.ndarray) -> KeypointResult:
        """Both masks native-orientation, same (H, W) shape -- builds the
        (forceps, cannula, union) input exactly like ``ToolKeypointDataset._load_mask_input``."""
        per_class = np.stack([forceps_mask, cannula_mask]).astype(np.float32)
        union = per_class.max(axis=0, keepdims=True)
        mask_input = np.concatenate([per_class, union], axis=0)
        input_tensor = torch.from_numpy(mask_input).unsqueeze(0).to(self.device)
        with torch.no_grad():
            heatmap_logits, presence_logits = self.model(input_tensor)
            heatmap = torch.sigmoid(heatmap_logits)[0].cpu().numpy()
            presence = torch.sigmoid(presence_logits)[0].cpu().numpy()
        candidates = _extract_candidates(heatmap, presence, self.channel_names, max_candidates=self.max_candidates)
        return KeypointResult(heatmap=heatmap, presence=presence, channel_names=self.channel_names, candidates=candidates)
