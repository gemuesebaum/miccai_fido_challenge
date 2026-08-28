"""Adapter for the official VascX color-fundus vessel ensemble."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .baseclass import RepresentationGenerator, RepresentationResult


class VascXSegmenter(RepresentationGenerator):
    """Run the VascX vessel ensemble on a color fundus image.

    The official model includes its own fundus-bound detection, square crop,
    contrast-enhanced auxiliary channel, normalization, and sliding-window
    inference. The Hugging Face checkpoint is downloaded lazily by the official
    ``retinalysis-inference`` package on the first call to :meth:`generate`.

    VascX is intended for color fundus images. Applying it to a structural OCT
    en-face image is deliberately rejected unless ``allow_grayscale=True``.
    """

    DEFAULT_MODEL = "Eyened/vascx:vessels/vessels_july24.pt"

    def __init__(
        self,
        *,
        repository: str | Path,
        inference_repository: str | Path | None = None,
        fundusprep_repository: str | Path | None = None,
        model: str = DEFAULT_MODEL,
        checkpoint: str | Path | None = None,
        device: str | None = None,
        vessel_class_index: int = 1,
        allow_grayscale: bool = False,
        fundus_preprocessing: bool = True,
    ) -> None:
        if vessel_class_index < 0:
            raise ValueError("vessel_class_index must be non-negative")

        self.repository = Path(repository).resolve()
        if not (self.repository / "vascx_models").is_dir():
            raise FileNotFoundError(f"VascX repository not found: {self.repository}")

        external_root = self.repository.parent
        self.inference_repository = Path(
            inference_repository or external_root / "retinalysis-inference"
        ).resolve()
        self.fundusprep_repository = Path(
            fundusprep_repository or external_root / "retinalysis-fundusprep"
        ).resolve()
        self.model_name = model
        self.checkpoint = Path(checkpoint).resolve() if checkpoint is not None else None
        self.device_name = device
        self.vessel_class_index = vessel_class_index
        self.allow_grayscale = allow_grayscale
        self.fundus_preprocessing = fundus_preprocessing
        self._ensemble: Any | None = None

    def generate(
        self,
        image: NDArray[np.generic],
        *,
        fundus_preprocessing: bool | None = None,
    ) -> RepresentationResult:
        """Segment vessels in ``image``.

        Set ``fundus_preprocessing=False`` for an already cropped and prepared
        image such as the FIDO OCT en-face projection. This bypasses VascX's
        color-fundus bounds crop while retaining its model resize,
        normalization, and required contrast-enhanced input channel.
        """
        use_fundus_preprocessing = (
            self.fundus_preprocessing
            if fundus_preprocessing is None
            else fundus_preprocessing
        )
        source = self._prepare_rgb(image)
        source_shape = source.shape[:2]
        ensemble = self._load_ensemble()
        started = perf_counter()

        # The official dataset reader currently consumes paths. A temporary PNG
        # keeps all upstream preprocessing intact without adding persistent files.
        with tempfile.TemporaryDirectory(prefix="fido-vascx-") as directory:
            input_path = Path(directory) / "fundus.png"
            Image.fromarray(source).save(input_path)
            dataloader = ensemble._make_inference_dataloader(
                {"images": [{"id": "fundus", "image": str(input_path)}]},
                preprocess=use_fundus_preprocessing,
                batch_size=1,
                num_workers=0,
                ignore_exceptions=False,
            )
            batch = next(iter(dataloader))
            item = ensemble._predict_output_batch(batch)[0]

        probabilities = np.asarray(item["probabilities"], dtype=np.float32)
        if probabilities.ndim != 3:
            raise RuntimeError(
                f"VascX returned probabilities with shape {probabilities.shape}; expected HxWxC"
            )
        if self.vessel_class_index >= probabilities.shape[-1]:
            raise RuntimeError(
                f"VascX has {probabilities.shape[-1]} output classes, so class index "
                f"{self.vessel_class_index} is invalid"
            )
        probability = probabilities[..., self.vessel_class_index]

        # Undo the official square fundus crop only when it was applied. On OCT,
        # falsely detected fundus bounds would shrink the mask into the input.
        transform = dataloader.dataset.transform
        try:
            restored = transform.undo_item(
                {"image": probability, "metadata": batch["metadata"][0]},
                preprocess=use_fundus_preprocessing,
            )["image"]
        except (AttributeError, KeyError, TypeError, ValueError):
            restored = cv2.resize(
                probability,
                (source_shape[1], source_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        restored = np.asarray(restored, dtype=np.float32)
        if restored.shape != source_shape:
            restored = cv2.resize(
                restored,
                (source_shape[1], source_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        return RepresentationResult(
            image=np.ascontiguousarray(np.clip(restored, 0.0, 1.0), dtype=np.float32),
            kind="vessel_probability",
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "model": self.model_name if self.checkpoint is None else str(self.checkpoint),
                "device": str(ensemble.get_device()),
                "source_shape": source_shape,
                "model_probability_shape": probability.shape,
                "vessel_class_index": self.vessel_class_index,
                "fundus_preprocessing": use_fundus_preprocessing,
            },
        )

    def _load_ensemble(self):
        if self._ensemble is not None:
            return self._ensemble

        for repository, package in (
            (self.fundusprep_repository, "rtnls_fundusprep"),
            (self.inference_repository, "rtnls_inference"),
        ):
            if not (repository / package).is_dir():
                raise FileNotFoundError(
                    f"Required VascX dependency repository not found: {repository}"
                )
            if str(repository) not in sys.path:
                sys.path.insert(0, str(repository))

        try:
            import torch
            from rtnls_inference import SegmentationEnsemble
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "VascX dependencies are missing from this notebook kernel. Install the "
                "project's 'vascx' extra and restart the kernel."
            ) from error

        device = torch.device(
            self.device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for VascX but is unavailable")

        if self.checkpoint is None:
            ensemble = SegmentationEnsemble.from_huggingface(self.model_name)
        else:
            self._require_checkpoint(self.checkpoint)
            ensemble = SegmentationEnsemble.from_torchscript(self.checkpoint)
        self._ensemble = ensemble.to(device).eval()
        return self._ensemble

    @staticmethod
    def _require_checkpoint(path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"VascX checkpoint not found: {path}")
        with path.open("rb") as handle:
            header = handle.read(40)
        if header.startswith(b"version https://git-lfs.github.com"):
            raise RuntimeError(
                f"{path} is only a Git LFS pointer. Run `git -C {path.parents[1]} lfs pull` "
                "or omit checkpoint to use the lazy Hugging Face download."
            )

    def _prepare_rgb(self, image: NDArray[np.generic]) -> NDArray[np.uint8]:
        array = np.asarray(image)
        if array.ndim == 2:
            if not self.allow_grayscale:
                raise ValueError(
                    "VascX expects an RGB color fundus image. Set allow_grayscale=True only "
                    "for an explicit out-of-domain experiment."
                )
            array = np.repeat(array[..., None], 3, axis=2)
        elif array.ndim == 3 and array.shape[2] >= 3:
            array = array[..., :3]
        else:
            raise ValueError(f"VascX input must be HxW RGB, got {array.shape}")

        if np.issubdtype(array.dtype, np.floating):
            finite = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            if finite.max(initial=0.0) <= 1.0:
                finite *= 255.0
            array = np.clip(finite, 0.0, 255.0)
        return np.ascontiguousarray(array, dtype=np.uint8)
