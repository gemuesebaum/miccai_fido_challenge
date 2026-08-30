"""Official raw Task-2 microscope segmentation reader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from fido_pipeline.data.fido_dataset import FidoCaseRef


@dataclass(frozen=True, slots=True)
class RawMicroscopeAnnotation:
    case_id: str
    class_names: tuple[str, ...]
    probability: np.ndarray
    inverted_source_classes: tuple[str, ...] = ()
    convention_flags: tuple[str, ...] = ()


class RawMicroscopeAnnotationReader:
    """Load the five per-frame masks shipped inside the raw scenario tree."""

    CLASS_FILES = (
        ("vessels", "arteriesorveins.png"),
        ("ilm", "ilm.png"),
        ("forceps", "forceps.png"),
        ("endoilluminator", "endoilluminator.png"),
        ("cannula", "cannula.png"),
    )
    EXPECTED_INVERTED_CLASSES = frozenset({"ilm"})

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
        channels, inverted_classes, convention_flags = [], [], []
        expected_shape = None
        for class_name, filename in self.CLASS_FILES:
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"missing raw microscope annotation: {path}")
            with Image.open(path) as image:
                channel = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            if class_name == "ilm":
                white = channel >= .5
                white_pixels = int(white.sum())
                black_pixels = int(white.size - white_pixels)
                if white_pixels == black_pixels:
                    flag = (
                        "ilm_equal_binary_areas: falling back to expected black "
                        f"foreground convention ({black_pixels}/{white.size} pixels)"
                    )
                    convention_flags.append(flag)
                    warnings.warn(f"{reference.case_id}: {flag}", RuntimeWarning, stacklevel=2)
                    channel = 1.0 - channel
                    inverted_classes.append(class_name)
                elif black_pixels < white_pixels:
                    channel = 1.0 - channel
                    inverted_classes.append(class_name)
                else:
                    flag = (
                        "ilm_already_white_foreground: expected black ILM foreground "
                        f"but found minority white class ({white_pixels}/{white.size} pixels)"
                    )
                    convention_flags.append(flag)
                    warnings.warn(f"{reference.case_id}: {flag}", RuntimeWarning, stacklevel=2)
            if expected_shape is None:
                expected_shape = channel.shape
            elif channel.shape != expected_shape:
                raise ValueError(f"inconsistent annotation shape in {directory}")
            channels.append(channel)
        probability = np.ascontiguousarray(np.stack(channels), dtype=np.float32)
        return RawMicroscopeAnnotation(
            case_id=reference.case_id,
            class_names=self.class_names,
            probability=probability,
            inverted_source_classes=tuple(inverted_classes),
            convention_flags=tuple(convention_flags),
        )
