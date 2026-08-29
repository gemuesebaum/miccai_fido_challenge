"""Independent fundus and raw-OCT semantic segmentation datasets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fido_pipeline.data import FidoDataset, SegmentedFidoDataset
from fido_pipeline.enface import ProjectionGenerator, ProjectionSpec

from .targets import OCTTargetStore
from .annotations import RawMicroscopeAnnotationReader


def _resize_channels(array: np.ndarray, shape: tuple[int, int], interpolation: int) -> np.ndarray:
    height, width = shape
    return np.stack([
        cv2.resize(channel, (width, height), interpolation=interpolation)
        for channel in array
    ]).astype(np.float32)


def _robust_volume(volume: np.ndarray) -> np.ndarray:
    value = volume.astype(np.float32)
    low, high = np.percentile(value, (0.5, 99.5))
    if high <= low:
        return np.zeros_like(value)
    return np.ascontiguousarray(np.clip((value - low) / (high - low), 0, 1))


class FundusSegmentationDataset(Sequence):
    """Raw microscope RGB with annotations from each frame's Segmentation folder."""

    def __init__(
        self,
        raw_root: str | Path,
        label_root: str | Path | None = None,
        *,
        output_shape: tuple[int, int] = (512, 512),
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.annotations = RawMicroscopeAnnotationReader()
        self.labels = None if label_root is None else SegmentedFidoDataset(label_root)
        self.references = tuple(
            reference for reference in self.raw.references
            if (
                self.annotations.available(reference) if self.labels is None
                else reference.case_id in set(self.labels.case_ids)
            )
        )
        if not self.references:
            raise ValueError("raw data and microscope labels have no common cases")
        self.case_ids = tuple(ref.case_id for ref in self.references)
        self.output_shape = output_shape

    def __len__(self): return len(self.references)

    def __getitem__(self, index):
        case = self.raw.load(self.references[index])
        if self.labels is None:
            probability = self.annotations.load(self.references[index]).probability
        else:
            probability = self.labels.find(case.case_id).stereo_probability
        height, width = self.output_shape
        image = cv2.resize(case.microscope_image, (width, height), interpolation=cv2.INTER_AREA)
        target = _resize_channels(probability, self.output_shape, cv2.INTER_LINEAR)
        return {
            "input": np.moveaxis(image.astype(np.float32) / 255.0, -1, 0),
            "target": target,
            "valid": np.ones((1, height, width), dtype=np.float32),
            "case_id": case.case_id,
            "scenario": case.metadata["scenario"],
        }


class OCTSegmentationDataset(Sequence):
    """Native raw OCT volumes with inverse-warped OCT-space targets."""

    def __init__(
        self,
        raw_root: str | Path,
        target_root: str | Path,
        *,
        output_shape: tuple[int, int] = (512, 512),
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.targets = OCTTargetStore(target_root)
        self.references = tuple(
            ref for ref in self.raw.references if self.targets.path(ref.case_id).is_file()
        )
        if not self.references:
            raise ValueError("raw data and generated OCT targets have no common cases")
        self.case_ids = tuple(ref.case_id for ref in self.references)
        self.output_shape = output_shape

    def __len__(self): return len(self.references)

    def __getitem__(self, index):
        case = self.raw.load(self.references[index])
        target = self.targets.load(case.case_id)
        probability = _resize_channels(target.probability, self.output_shape, cv2.INTER_LINEAR)
        valid = _resize_channels(target.valid, self.output_shape, cv2.INTER_NEAREST)
        # Model contract is B,C,axial,slow-scan,fast-scan.
        axial_first = np.moveaxis(_robust_volume(case.oct_volume), case.geometry.axial_axis, 0)
        return {
            "input": axial_first[None],
            "target": probability,
            "valid": valid,
            "case_id": case.case_id,
            "scenario": case.metadata["scenario"],
        }


@dataclass(frozen=True, slots=True)
class CachedProjectionSample:
    case_id: str
    scenario: str
    input: np.ndarray
    target: np.ndarray
    valid: np.ndarray


class InMemoryOCTProjectionDataset(Sequence):
    """Eager native-grid OCT projections and inverse-warped labels.

    Raw volumes are released after their three projections are computed. Arrays
    are cached as float16 by default and converted to float32 when indexed.
    This roughly halves RAM use without quantizing the stored labels to bytes.
    """

    DEFAULT_PROJECTIONS = (
        ProjectionSpec("full_std", "std"),
        ProjectionSpec("full_mean", "mean"),
        ProjectionSpec("p10_shadow", "percentile", percentile=10, invert=True),
    )

    def __init__(
        self,
        raw_root: str | Path,
        target_root: str | Path,
        *,
        projection_specs: tuple[ProjectionSpec, ...] | None = None,
        cache_dtype: np.dtype | type = np.float16,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.targets = OCTTargetStore(target_root)
        self.projection_specs = tuple(projection_specs or self.DEFAULT_PROJECTIONS)
        if not self.projection_specs:
            raise ValueError("at least one OCT projection is required")
        self.cache_dtype = np.dtype(cache_dtype)
        references = tuple(
            reference for reference in self.raw.references
            if self.targets.path(reference.case_id).is_file()
        )
        if not references:
            raise ValueError("raw data and generated OCT targets have no common cases")
        self._samples: list[CachedProjectionSample] = []
        total = len(references)
        for index, reference in enumerate(references, start=1):
            case = self.raw.load(reference)
            target = self.targets.load(case.case_id)
            channels = np.stack([
                ProjectionGenerator(specification).generate(case).image
                for specification in self.projection_specs
            ])
            if channels.shape[1:] != target.probability.shape[1:]:
                raise ValueError(
                    f"projection/target grid mismatch for {case.case_id}: "
                    f"{channels.shape[1:]} != {target.probability.shape[1:]}"
                )
            self._samples.append(CachedProjectionSample(
                case_id=case.case_id,
                scenario=str(case.metadata["scenario"]),
                input=np.ascontiguousarray(channels, dtype=self.cache_dtype),
                target=np.ascontiguousarray(target.probability, dtype=self.cache_dtype),
                valid=np.ascontiguousarray(target.valid, dtype=self.cache_dtype),
            ))
            if progress is not None:
                progress(index, total, case.case_id)
        self.case_ids = tuple(sample.case_id for sample in self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict:
        sample = self._samples[index]
        return {
            "input": sample.input.astype(np.float32, copy=False),
            "target": sample.target.astype(np.float32, copy=False),
            "valid": sample.valid.astype(np.float32, copy=False),
            "case_id": sample.case_id,
            "scenario": sample.scenario,
        }

    @property
    def projection_names(self) -> tuple[str, ...]:
        return tuple(specification.name for specification in self.projection_specs)

    @property
    def cache_bytes(self) -> int:
        return sum(
            sample.input.nbytes + sample.target.nbytes + sample.valid.nbytes
            for sample in self._samples
        )
