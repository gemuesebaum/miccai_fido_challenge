"""Official raw Task-2 microscope segmentation reader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.data.fido_dataset import FidoCaseRef


@dataclass(frozen=True, slots=True)
class RawMicroscopeAnnotation:
    case_id: str
    class_names: tuple[str, ...]
    probability: np.ndarray


class RawMicroscopeAnnotationReader:
    """Load the five per-frame masks shipped inside the raw scenario tree."""

    CLASS_FILES = (
        ("vessels", "arteriesorveins.png"),
        ("ilm", "ilm.png"),
        ("forceps", "forceps.png"),
        ("endoilluminator", "endoilluminator.png"),
        ("cannula", "cannula.png"),
    )

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.CLASS_FILES)

    def directory(self, reference: FidoCaseRef) -> Path:
        return reference.microscope_path.parent / "Segmentation"

    def available(self, reference: FidoCaseRef) -> bool:
        directory = self.directory(reference)
        return all((directory / filename).is_file() for _, filename in self.CLASS_FILES)

    def load(self, reference: FidoCaseRef) -> RawMicroscopeAnnotation:
        directory = self.directory(reference)
        channels = []
        expected_shape = None
        for _, filename in self.CLASS_FILES:
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"missing raw microscope annotation: {path}")
            with Image.open(path) as image:
                channel = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            if expected_shape is None:
                expected_shape = channel.shape
            elif channel.shape != expected_shape:
                raise ValueError(f"inconsistent annotation shape in {directory}")
            channels.append(channel)
        return RawMicroscopeAnnotation(
            case_id=reference.case_id,
            class_names=self.class_names,
            probability=np.ascontiguousarray(np.stack(channels), dtype=np.float32),
        )
