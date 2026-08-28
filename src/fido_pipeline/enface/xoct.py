from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol
import importlib
import shutil
import sys
import tempfile
import warnings
from urllib.request import Request, urlopen

import cv2
import numpy as np
from numpy.typing import NDArray

from fido_pipeline.data.models import FidoCase
from .baseclass import EnfaceGenerator, EnfaceResult
from .projection import normalize_robust

XOCTProjection = Literal["mean", "max", "percentile"]
XOCTVariant = Literal["3m", "6m"]


class XOCTCheckpointManager:
    """Resolve XOCT generators and download only a requested missing variant."""

    URLS: dict[XOCTVariant, str] = {
        "3m": (
            "https://huggingface.co/pooyakhosravi/xoct/resolve/main/"
            "checkpoints_3M/xoct_gn_3M/latest_net_G.pth?download=true"
        ),
        "6m": (
            "https://huggingface.co/pooyakhosravi/xoct/resolve/main/"
            "checkpoints_6M/xoct_gn_6M/latest_net_G.pth?download=true"
        ),
    }

    def __init__(self, root: str | Path = "weights/xoct") -> None:
        self.root = Path(root).resolve()

    def path(self, variant: XOCTVariant) -> Path:
        self._validate_variant(variant)
        return self.root / variant / "latest_net_G.pth"

    def resolve(self, variant: XOCTVariant, *, download: bool = True) -> Path:
        """Return a local checkpoint, downloading atomically only when absent."""
        destination = self.path(variant)
        if destination.is_file() and destination.stat().st_size > 1024:
            return destination
        if not download:
            raise FileNotFoundError(
                f"XOCT-{variant.upper()} checkpoint is absent: {destination}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading XOCT-{variant.upper()} generator to {destination} ...")
        request = Request(self.URLS[variant], headers={"User-Agent": "fido-pipeline/0.1"})
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                with urlopen(request, timeout=300) as response:
                    shutil.copyfileobj(response, temporary)
                if temporary.tell() <= 1024:
                    raise RuntimeError(f"Downloaded XOCT-{variant.upper()} file is unexpectedly small")
                temporary_path.replace(destination)
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise
        print(f"XOCT-{variant.upper()} checkpoint ready ({destination.stat().st_size / 2**20:.1f} MiB)")
        return destination

    @classmethod
    def _validate_variant(cls, variant: str) -> None:
        if variant not in cls.URLS:
            raise ValueError("XOCT variant must be '3m' or '6m'")


class XOCTBackend(Protocol):
    """Minimal boundary between our pipeline and an XOCT implementation."""

    def predict(self, normalized_volume: NDArray[np.float32]) -> NDArray[np.float32]:
        """Translate a D×H×W OCT volume in [-1, 1] to OCTA in [0, 1]."""


@dataclass(frozen=True, slots=True)
class XOCTConfig:
    target_shape: tuple[int, int, int] = (256, 256, 256)
    projection: XOCTProjection = "mean"
    percentile: float = 90.0
    restore_source_size: bool = True

    def __post_init__(self) -> None:
        if any(size <= 0 for size in self.target_shape):
            raise ValueError("target_shape must contain positive dimensions")
        if self.projection == "percentile" and not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be in [0, 100]")


class XOCTGenerator(EnfaceGenerator):
    """Generate a vascular en-face image through the official XOCT generator.

    Preprocessing is intentionally explicit: FIDO uint8 intensities are mapped
    to XOCT's training interval [-1, 1], and non-matching geometry is resampled
    to 256³. The returned image is resized back to the source en-face plane.
    """

    def __init__(self, backend: XOCTBackend, config: XOCTConfig | None = None):
        self.backend = backend
        self.config = config or XOCTConfig()

    def generate(self, case: FidoCase) -> EnfaceResult:
        started = perf_counter()
        normalized = normalize_xoct_input(case.oct_volume)
        axial_first = np.moveaxis(normalized, case.geometry.axial_axis, 0)
        prepared = resize_volume(axial_first, self.config.target_shape)
        octa = np.asarray(self.backend.predict(prepared), dtype=np.float32)
        if octa.shape != self.config.target_shape:
            raise ValueError(f"XOCT backend returned {octa.shape}; expected {self.config.target_shape}")
        if not np.isfinite(octa).all():
            raise ValueError("XOCT backend produced non-finite values")
        octa = np.clip(octa, 0, 1)
        if self.config.projection == "mean":
            projected = octa.mean(axis=0)
        elif self.config.projection == "max":
            projected = octa.max(axis=0)
        else:
            projected = np.percentile(octa, self.config.percentile, axis=0)
        image = normalize_robust(projected)
        source_plane = tuple(case.oct_volume.shape[index] for index in case.geometry.enface_axes)
        if self.config.restore_source_size and image.shape != source_plane:
            image = cv2.resize(image, (source_plane[1], source_plane[0]), interpolation=cv2.INTER_LINEAR)
        return EnfaceResult(
            image=np.ascontiguousarray(image, dtype=np.float32),
            method=f"xoct_{self.config.projection}",
            source_shape=tuple(int(value) for value in case.oct_volume.shape),
            transform_to_volume=np.eye(3, dtype=np.float64),
            runtime_ms=(perf_counter() - started) * 1000,
            diagnostics={
                "backend": type(self.backend).__name__,
                "input_shape": tuple(case.oct_volume.shape),
                "input_axis_order": case.geometry.axis_order,
                "axial_axis": case.geometry.axial_axis,
                "model_axis_order": ("axial", "slow_scan", "fast_scan"),
                "model_shape": self.config.target_shape,
                "projection": self.config.projection,
                "domain_warning": "XOCT was trained on clinical OCTA-500, not synthetic FIDO iOCT",
            },
        )


def normalize_xoct_input(volume: NDArray[np.generic]) -> NDArray[np.float32]:
    array = np.asarray(volume)
    if array.ndim != 3:
        raise ValueError("XOCT input must be D×H×W")
    if not np.isfinite(array).all():
        raise ValueError("XOCT input contains non-finite values")
    values = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        limit = float(np.iinfo(array.dtype).max)
        values = values / limit
    elif values.min() < 0 or values.max() > 1:
        low, high = np.percentile(values, (0.5, 99.5))
        values = np.zeros_like(values) if high <= low else np.clip((values - low) / (high - low), 0, 1)
    return np.ascontiguousarray(values * 2.0 - 1.0, dtype=np.float32)


def resize_volume(volume: NDArray[np.float32], shape: tuple[int, int, int]) -> NDArray[np.float32]:
    if volume.shape == shape:
        return np.ascontiguousarray(volume, dtype=np.float32)
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:
        raise RuntimeError("Resampling a non-256³ XOCT input requires PyTorch") from error
    tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None]
    resized = functional.interpolate(tensor, size=shape, mode="trilinear", align_corners=False)
    return resized[0, 0].numpy().astype(np.float32, copy=False)


class OfficialXOCTBackend:
    """Lazy, inference-only adapter for ``uci-cbcl/XOCT``.

    It loads the 3D portion of the official checkpoint directly. This avoids
    fabricated retinal-layer masks: those masks condition XOCT's auxiliary 2D
    projection heads, while its volumetric generator depends only on OCT.
    """

    def __init__(
        self,
        repository: str | Path,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        patches_per_axis: int = 4,
        patch_size: int = 96,
    ) -> None:
        self.repository = Path(repository).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        if device not in {"auto", "cpu", "cuda"} and not device.startswith("cuda:"):
            raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:<index>'")
        self.device_name = device
        self.patches_per_axis = patches_per_axis
        self.patch_size = patch_size
        self._model = None
        if patches_per_axis < 1 or patch_size < 32:
            raise ValueError("invalid XOCT sliding-window configuration")

    def _load(self):
        if self._model is not None:
            return self._model
        if not (self.repository / "models" / "msff3d_generator.py").is_file():
            raise FileNotFoundError(f"Not an official XOCT checkout: {self.repository}")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"XOCT checkpoint not found: {self.checkpoint}")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("OfficialXOCTBackend requires PyTorch") from error
        sys.path.insert(0, str(self.repository))
        try:
            module = importlib.import_module("models.msff3d_generator")
            module_path = Path(module.__file__).resolve()
            if self.repository not in module_path.parents:
                raise ImportError(f"Python resolved a different 'models' package at {module_path}")
            model = module.UNet3DMSFF(
                in_channels=1, out_channels=1, base_ch=64, max_ch=512,
                norm="group", force_skip=True, add_scale=True,
            )
        finally:
            sys.path.pop(0)
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        generator_state = {}
        for key, value in state.items():
            clean = key.removeprefix("module.")
            if clean.startswith("generator_3d."):
                generator_state[clean.removeprefix("generator_3d.")] = value
        if not generator_state:
            generator_state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(generator_state, strict=True)
        requested_device = self.device_name
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(requested_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested for XOCT but is unavailable. "
                "Use device='auto' or device='cpu', or run the notebook on a CUDA-enabled host."
            )
        if device.type == "cpu":
            warnings.warn(
                "XOCT is running on CPU. Its 3D sliding-window inference may be very slow.",
                RuntimeWarning,
                stacklevel=2,
            )
        print(f"XOCT inference device: {device}")
        self._model = model.eval().to(device)
        return self._model

    def predict(self, normalized_volume: NDArray[np.float32]) -> NDArray[np.float32]:
        import torch

        model = self._load()
        device = next(model.parameters()).device
        source = torch.from_numpy(np.ascontiguousarray(normalized_volume))[None, None].to(device)
        _, _, _, height, width = source.shape
        if self.patch_size > min(height, width):
            raise ValueError("XOCT patch_size exceeds the input lateral dimensions")
        starts_y = torch.linspace(0, height - self.patch_size, self.patches_per_axis).long().tolist()
        starts_x = torch.linspace(0, width - self.patch_size, self.patches_per_axis).long().tolist()
        output = torch.zeros_like(source)
        count = torch.zeros_like(source)
        with torch.inference_mode():
            for y in starts_y:
                for x in starts_x:
                    patch = source[..., y:y + self.patch_size, x:x + self.patch_size]
                    prediction, _ = model(patch)
                    output[..., y:y + self.patch_size, x:x + self.patch_size] += prediction
                    count[..., y:y + self.patch_size, x:x + self.patch_size] += 1
        translated = (output / count.clamp_min(1) + 1.0) / 2.0
        return translated[0, 0].clamp(0, 1).cpu().numpy().astype(np.float32, copy=False)
