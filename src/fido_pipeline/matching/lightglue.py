"""Standalone SIFT-LightGlue adapter for cross-modal image trials."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .baseclass import MatchResult, Matcher


def _image_tensor(image: NDArray[np.generic], torch: Any) -> Any:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"LightGlue input must be H×W or H×W×3, got {array.shape}")
    array = array.astype(np.float32)
    if array.max(initial=0) > 1:
        array /= 255.0
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).clamp(0, 1)


class SIFTLightGlueMatcher(Matcher):
    """OpenCV SIFT features followed by pretrained LightGlue matching."""

    def __init__(
        self,
        *,
        repository: str | Path | None = None,
        max_keypoints: int = 4096,
        detection_threshold: float = 0.003,
        filter_threshold: float = 0.1,
        resize: int | None = 1024,
        device: str | None = None,
        extractor: Any | None = None,
        matcher: Any | None = None,
    ) -> None:
        if max_keypoints <= 0:
            raise ValueError("max_keypoints must be positive")
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.resize = resize
        if extractor is None or matcher is None:
            if repository is not None:
                root = Path(repository).resolve()
                if not (root / "lightglue").is_dir():
                    raise FileNotFoundError(f"LightGlue repository not found: {root}")
                if str(root) not in sys.path:
                    sys.path.insert(0, str(root))
            try:
                from lightglue import LightGlue, SIFT
            except ModuleNotFoundError as error:
                raise ModuleNotFoundError(
                    f"LightGlue dependency '{error.name}' is missing from {sys.executable}"
                ) from error
            extractor = SIFT(
                max_num_keypoints=max_keypoints,
                backend="opencv",
                detection_threshold=detection_threshold,
            )
            matcher = LightGlue(features="sift", filter_threshold=filter_threshold)
        self.extractor = extractor.eval().to(self.device)
        self.matcher = matcher.eval().to(self.device)

    def match(self, fixed: NDArray[np.generic], moving: NDArray[np.generic]) -> MatchResult:
        torch = self.torch
        image0 = _image_tensor(fixed, torch).to(self.device)
        image1 = _image_tensor(moving, torch).to(self.device)
        started = perf_counter()
        with torch.inference_mode():
            features0 = self.extractor.extract(image0, resize=self.resize)
            features1 = self.extractor.extract(image1, resize=self.resize)
            prediction = self.matcher({"image0": features0, "image1": features1})
            pairs = prediction["matches"][0]
            confidence = prediction["scores"][0]
            points0 = features0["keypoints"][0][pairs[:, 0]]
            points1 = features1["keypoints"][0][pairs[:, 1]]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return MatchResult(
            points_fixed=points0.detach().cpu().numpy().astype(np.float32),
            points_moving=points1.detach().cpu().numpy().astype(np.float32),
            confidence=confidence.detach().cpu().numpy().reshape(-1).astype(np.float32),
            method="sift-lightglue",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "device": self.device,
                "resize": self.resize,
                "fixed_keypoints": int(features0["keypoints"].shape[1]),
                "moving_keypoints": int(features1["keypoints"].shape[1]),
            },
        )
