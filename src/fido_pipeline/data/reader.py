from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .models import FidoCase, VolumeGeometry


def load_oct_volume(path: str | Path, *, npz_key: str | None = None) -> NDArray[np.generic]:
    """Load an explicit NPY/NPZ volume without guessing its axis order."""
    source = Path(path)
    if source.suffix.lower() == ".npy":
        volume = np.load(source, allow_pickle=False)
    elif source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            keys = list(archive.files)
            key = npz_key or (keys[0] if len(keys) == 1 else None)
            if key is None:
                raise ValueError(f"NPZ contains multiple arrays {keys}; specify npz_key")
            if key not in archive:
                raise KeyError(f"NPZ key {key!r} not found; available: {keys}")
            volume = archive[key]
    else:
        raise ValueError(f"Unsupported OCT format {source.suffix!r}; expected .npy or .npz")
    if volume.ndim != 3:
        raise ValueError(f"OCT volume must be 3D, got {volume.shape}")
    if not np.issubdtype(volume.dtype, np.number):
        raise TypeError(f"OCT volume must be numeric, got {volume.dtype}")
    if not np.isfinite(volume).all():
        raise ValueError("OCT volume contains NaN or infinite values")
    return volume


def load_fundus(path: str | Path) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_case(
    oct_path: str | Path,
    fundus_path: str | Path,
    *,
    case_id: str | None = None,
    npz_key: str | None = None,
) -> FidoCase:
    oct_source = Path(oct_path)
    return FidoCase(
        case_id=case_id or oct_source.stem,
        oct_volume=load_oct_volume(oct_source, npz_key=npz_key),
        microscope_image=load_fundus(fundus_path),
        geometry=VolumeGeometry(source=oct_source.resolve()),
    )

