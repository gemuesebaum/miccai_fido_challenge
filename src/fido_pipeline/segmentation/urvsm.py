"""Inference adapter for the external Universal Retinal Vessel Segmentation Model."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .baseclass import RepresentationGenerator, RepresentationResult


class URVSMSegmenter(RepresentationGenerator):
    """Run URVSM translation and iterative ResDO-UNet vessel segmentation."""

    def __init__(
        self,
        *,
        repository: str | Path,
        translation_checkpoint: str | Path | None = None,
        segmentation_checkpoint: str | Path | None = None,
        device: str | None = None,
        iterations: int = 2,
        use_translation: bool = True,
    ) -> None:
        if iterations < 1:
            raise ValueError("iterations must be at least one")
        import torch

        self.torch = torch
        self.repository = Path(repository).resolve()
        if not (self.repository / "models").is_dir():
            raise FileNotFoundError(f"URVSM repository not found: {self.repository}")
        if str(self.repository) not in sys.path:
            sys.path.insert(0, str(self.repository))
        from models.cyclegan import define_cyclegan_G
        from models.segmentation import ResDO_UNet

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.iterations = iterations
        self.use_translation = use_translation
        translation_path = Path(translation_checkpoint or self.repository / "ckpt/translation.pth")
        segmentation_path = Path(segmentation_checkpoint or self.repository / "ckpt/segmentation_resdo.pth")
        self._require_real_checkpoint(translation_path)
        self._require_real_checkpoint(segmentation_path)

        self.translation = define_cyclegan_G(3, 3, 64, "unet_128v", "instance", False)
        # The official URVSM files use legacy pickle serialization that is not
        # accepted by PyTorch 2.7's weights-only unpickler. Only load checkpoints
        # obtained from the trusted upstream URVSM repository.
        self.translation.load_state_dict(
            torch.load(translation_path, map_location="cpu", weights_only=False)
        )
        self.segmentation = ResDO_UNet(in_ch=4, out_ch=1)
        self.segmentation.load_state_dict(
            torch.load(segmentation_path, map_location="cpu", weights_only=False)
        )
        self.translation.to(self.device).eval()
        self.segmentation.to(self.device).eval()

    @staticmethod
    def _require_real_checkpoint(path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"URVSM checkpoint not found: {path}")
        with path.open("rb") as handle:
            header = handle.read(40)
        if header.startswith(b"version https://git-lfs.github.com"):
            raise RuntimeError(
                f"{path} is only a Git LFS pointer. Fetch the real URVSM weights with "
                f"`git -C {path.parents[1]} lfs pull`."
            )

    def generate(self, image: NDArray[np.generic]) -> RepresentationResult:
        torch = self.torch
        original_shape = np.asarray(image).shape[:2]
        prepared = self._prepare(image)
        tensor = torch.from_numpy(prepared.transpose(2, 0, 1)).unsqueeze(0).to(
            self.device, dtype=torch.float32
        )
        started = perf_counter()
        with torch.inference_mode():
            translated = self.translation(tensor).clamp(0, 1) if self.use_translation else tensor
            probability = torch.zeros(
                (1, 1, *translated.shape[-2:]), device=self.device, dtype=torch.float32
            )
            for _ in range(self.iterations):
                probability = self.segmentation(torch.cat((probability, translated), dim=1))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        output = probability[0, 0].detach().cpu().numpy().astype(np.float32)
        if output.shape != original_shape:
            output = cv2.resize(output, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_LINEAR)
        return RepresentationResult(
            image=np.ascontiguousarray(np.clip(output, 0, 1), dtype=np.float32),
            kind="vessel_probability",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "device": str(self.device),
                "iterations": self.iterations,
                "use_translation": self.use_translation,
                "model_input_shape": prepared.shape[:2],
                "source_shape": original_shape,
            },
        )

    @staticmethod
    def _prepare(image: NDArray[np.generic]) -> NDArray[np.float32]:
        array = np.asarray(image)
        if array.ndim == 3:
            channel = array[..., 1] if array.shape[2] >= 2 else array[..., 0]
        elif array.ndim == 2:
            channel = array
        else:
            raise ValueError(f"URVSM input must be H×W or H×W×C, got {array.shape}")
        channel = channel.astype(np.float32)
        if channel.max(initial=0) > 1:
            channel /= 255.0
        height, width = channel.shape
        target_height = max(32, round(height / 32) * 32)
        target_width = max(32, round(width / 32) * 32)
        if (target_height, target_width) != (height, width):
            channel = cv2.resize(channel, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2).clip(0, 1))
