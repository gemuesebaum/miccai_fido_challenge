"""Deterministic preprocessing matching the trained fundus and OCT models."""

from __future__ import annotations

import numpy as np

from fido_pipeline.data import FidoCase, VolumeGeometry
from fido_pipeline.enface import ProjectionGenerator
from fido_pipeline.training.datasets import InMemoryOCTProjectionDataset

from .baseclass import ModalityPreprocessor


class FundusPreprocessor(ModalityPreprocessor):
    def prepare(self, source: np.ndarray) -> tuple[np.ndarray, dict]:
        image = np.asarray(source)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("fundus input must be HxWx3 or HxWx4")
        image = image[..., :3].astype(np.float32)
        if image.max(initial=0) > 1:
            image /= 255.0
        return np.ascontiguousarray(np.moveaxis(image, -1, 0)), {
            "source_shape": tuple(source.shape), "prepared_shape": (3, *source.shape[:2]),
        }


class OCTProjectionPreprocessor(ModalityPreprocessor):
    """Generate the exact std/mean/dark three-channel legacy projection bank."""

    def __init__(self, projection_specs=None, *, flip_horizontal: bool = True) -> None:
        self.projection_specs = tuple(
            projection_specs or InMemoryOCTProjectionDataset.DEFAULT_PROJECTIONS
        )
        self.flip_horizontal = bool(flip_horizontal)

    def prepare(self, source: np.ndarray) -> tuple[np.ndarray, dict]:
        volume = np.asarray(source)
        if volume.ndim != 3:
            raise ValueError("OCT input must be a three-dimensional volume")
        # Official PNG stacking produces slow-scan, axial, fast-scan order.
        dummy = np.zeros((1, 1, 3), dtype=np.uint8)
        case = FidoCase(
            case_id="inference", oct_volume=volume, microscope_image=dummy,
            geometry=VolumeGeometry(
                axis_order=("slow_scan", "axial", "fast_scan"),
                expected_shape=None,
            ),
        )
        channels = np.stack([
            ProjectionGenerator(specification).generate(case).image
            for specification in self.projection_specs
        ]).astype(np.float32)
        if self.flip_horizontal:
            channels = np.flip(channels, axis=2)
        return np.ascontiguousarray(channels), {
            "source_shape": tuple(volume.shape),
            "prepared_shape": tuple(channels.shape),
            "projection_names": tuple(spec.name for spec in self.projection_specs),
            "orientation_operations": (
                ("flip_horizontal",) if self.flip_horizontal else ()
            ),
        }
