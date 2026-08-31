"""Independent fundus and raw-OCT semantic segmentation datasets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from fido_pipeline.data import FidoDataset, SegmentedFidoDataset
from fido_pipeline.enface import ProjectionGenerator, ProjectionSpec

from .targets import OCTTargetStore
from .annotations import RawMicroscopeAnnotationReader


class VesselOnlyElasticd:
    """Apply MONAI elasticity only when a crop contains no surgical tool."""

    def __init__(
        self, *, tool_indices: tuple[int, ...] = (2, 3, 4), probability: float = .30,
        magnitude_range: tuple[float, float] = (4., 8.),
    ) -> None:
        from monai.transforms import Rand2DElasticd
        self.tool_indices = tuple(tool_indices)
        self.elastic = Rand2DElasticd(
            keys=("input", "target", "valid"), prob=probability,
            spacing=(32, 32), magnitude_range=magnitude_range,
            rotate_range=(0.,), scale_range=(0., 0.),
            mode=("bilinear", "nearest", "nearest"),
            padding_mode="border",
        )

    def __call__(self, data):
        target = data["target"]
        if any(bool((target[index] >= .5).any()) for index in self.tool_indices):
            return data
        return self.elastic(data)


class FundusPhotometricd:
    """Camera-oriented RGB augmentation with named strength profiles."""

    PROFILES = {
        "hard": dict(
            intensity=(.6, .30), gamma=(.5, .55, 1.70), gaussian=(.3, .04),
            speckle=(.25, .08), color=(.35, .20), saturation=(.3, .65, 1.35),
            illumination=(.35, .30),
        ),
        "nnunet_v2": dict(
            intensity=(.15, .25), gamma=(.30, .7, 1.5), gaussian=(.30, .20),
            speckle=(0., 0.), color=(0., 0.), saturation=(0., 1., 1.),
            illumination=(0., 0.),
        ),
    }

    def __init__(self, profile: str = "hard") -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"unknown fundus augmentation profile: {profile}")
        self.profile = profile
        self.parameters = self.PROFILES[profile]

    def __call__(self, data):
        result = dict(data)
        image = torch.as_tensor(result["input"]).float()
        cfg = self.parameters
        probability, amount = cfg["intensity"]
        if self._draw(probability):
            image = image * self._uniform(1 - amount, 1 + amount)
        probability, low, high = cfg["gamma"]
        if self._draw(probability):
            image = image.clamp(1e-5, 1).pow(self._uniform(low, high))
        probability, maximum = cfg["color"]
        if self._draw(probability):
            gains = torch.empty((image.shape[0], 1, 1)).uniform_(1 - maximum, 1 + maximum)
            image = image * gains.to(image)
        probability, low, high = cfg["saturation"]
        if self._draw(probability) and image.shape[0] == 3:
            gray = image.mean(dim=0, keepdim=True)
            image = gray + (image - gray) * self._uniform(low, high)
        probability, maximum = cfg["illumination"]
        if self._draw(probability):
            height, width = image.shape[-2:]
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij",
            )
            angle = self._uniform(0, 2 * np.pi)
            gradient = torch.cos(torch.tensor(angle)) * xx + torch.sin(torch.tensor(angle)) * yy
            radial = (xx.square() + yy.square()).clamp(0, 1)
            field = 1 + self._uniform(-maximum, maximum) * gradient
            field *= 1 - self._uniform(0, maximum) * radial
            image = image * field.to(image)[None]
        probability, maximum = cfg["gaussian"]
        if self._draw(probability):
            image = image + torch.randn_like(image) * self._uniform(0, maximum)
        probability, maximum = cfg["speckle"]
        if self._draw(probability):
            image = image + image * torch.randn_like(image) * self._uniform(0, maximum)
        result["input"] = image.clamp(0, 1)
        return result

    @staticmethod
    def _draw(probability):
        return bool(torch.rand(()) < probability)

    @staticmethod
    def _uniform(low, high):
        return float(torch.empty(()).uniform_(low, high))


class NNUNetV2LowResolutiond:
    """nnU-Net's occasional downsample/upsample resolution simulation."""

    def __init__(self, probability: float = .25) -> None:
        self.probability = float(probability)

    def __call__(self, data):
        if torch.rand(()) >= self.probability:
            return data
        result = dict(data)
        image = torch.as_tensor(result["input"]).float()
        scale = float(torch.empty(()).uniform_(.5, 1.))
        shape = image.shape[-2:]
        reduced = torch.nn.functional.interpolate(
            image[None], scale_factor=scale, mode="bilinear", align_corners=False,
            recompute_scale_factor=True,
        )
        result["input"] = torch.nn.functional.interpolate(
            reduced, size=shape, mode="bilinear", align_corners=False,
        )[0]
        return result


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


@dataclass(frozen=True, slots=True)
class CachedFundusSample:
    case_id: str
    scenario: str
    input: np.ndarray
    target: np.ndarray
    valid: np.ndarray


class InMemoryNativeFundusDataset(Sequence):
    """Eager RGB microscope images with their exact native class masks.

    Images and masks are resized once and cached as uint8. There is no OCT
    projection, homography, margin, dilation, or label smoothing in this path.
    """

    def __init__(
        self,
        raw_root: str | Path,
        *,
        cache_shape: tuple[int, int] | None = None,
        case_ids: Sequence[str] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.annotations = RawMicroscopeAnnotationReader()
        self.class_names = self.annotations.class_names
        self.cache_shape = None if cache_shape is None else tuple(map(int, cache_shape))
        if self.cache_shape is not None and min(self.cache_shape) <= 0:
            raise ValueError("cache_shape must be positive")
        selected_case_ids = None if case_ids is None else set(case_ids)
        references = tuple(
            reference for reference in self.raw.references
            if self.annotations.available(reference)
            and (selected_case_ids is None or reference.case_id in selected_case_ids)
        )
        if not references:
            raise ValueError("no microscope cases with native annotations were found")
        self._samples: list[CachedFundusSample] = []
        for index, reference in enumerate(references, start=1):
            annotation = self.annotations.load(reference)
            with Image.open(reference.microscope_path) as source_image:
                microscope_image = np.asarray(source_image.convert("RGB"), dtype=np.uint8)
            if self.cache_shape is None:
                image = microscope_image
                target = annotation.probability
            else:
                height, width = self.cache_shape
                image = cv2.resize(
                    microscope_image, (width, height), interpolation=cv2.INTER_AREA,
                )
                target = _resize_channels(
                    annotation.probability, self.cache_shape, cv2.INTER_NEAREST,
                )
            target = (target >= .5).astype(np.uint8)
            height, width = target.shape[-2:]
            self._samples.append(CachedFundusSample(
                case_id=reference.case_id,
                scenario=str(reference.scenario),
                input=np.ascontiguousarray(np.moveaxis(image, -1, 0), dtype=np.uint8),
                target=np.ascontiguousarray(target, dtype=np.uint8),
                valid=np.ones((1, height, width), dtype=np.uint8),
            ))
            if progress is not None:
                progress(index, len(references), reference.case_id)
        self.case_ids = tuple(sample.case_id for sample in self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict:
        sample = self._samples[index]
        return {
            "input": sample.input.astype(np.float32) / 255.0,
            "target": sample.target.astype(np.float32),
            "valid": sample.valid.astype(np.float32),
            "case_id": sample.case_id,
            "scenario": sample.scenario,
        }

    @property
    def cache_bytes(self) -> int:
        return sum(
            sample.input.nbytes + sample.target.nbytes + sample.valid.nbytes
            for sample in self._samples
        )


class MONAIFundusPatchDataset(Sequence):
    """Class-aware native-resolution fundus patches using MONAI transforms."""

    def __init__(
        self, dataset: Sequence, indices: Sequence[int], *,
        patch_shape: tuple[int, int] = (512, 512),
        samples_per_case: int = 1,
        augment: bool = True,
        augmentation_profile: str = "hard",
        sampling_regime: str = "weighted",
    ) -> None:
        try:
            from monai.transforms import (
                Compose, EnsureTyped,
                RandAffined, RandFlipd, RandWeightedCropd,
                RandGaussianSmoothd,
            )
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "MONAIFundusPatchDataset requires the project's training extra"
            ) from error
        self.dataset = dataset
        self.indices = tuple(map(int, indices))
        self.samples_per_case = int(samples_per_case)
        self.sampling_regime = sampling_regime
        self.categories = ("tool", "major_vessel", "thin_vessel", "context")
        if not self.indices or self.samples_per_case < 1:
            raise ValueError("indices must be non-empty and samples_per_case positive")
        if sampling_regime not in {"weighted", "structured"}:
            raise ValueError("sampling_regime must be weighted or structured")
        keys = ("input", "target", "valid")
        def make_transform(elastic_probability=.30, elastic_magnitude=(4., 8.)):
            transforms = [
                EnsureTyped(keys=(*keys, "sampling_weight"), dtype=None, track_meta=False),
                RandWeightedCropd(
                    keys=keys, w_key="sampling_weight", spatial_size=patch_shape,
                    num_samples=1,
                ),
            ]
            if augment:
                faithful = augmentation_profile == "nnunet_v2"
                transforms.extend([
                    RandFlipd(keys=keys, prob=.5, spatial_axis=0),
                    RandFlipd(keys=keys, prob=.5, spatial_axis=1),
                    RandAffined(
                        keys=keys, prob=1. if faithful else .85,
                        rotate_range=(np.pi if faithful else np.deg2rad(30.),),
                        scale_range=(((-.3, .8), (-.3, .8)) if faithful else (.15, .15)),
                        translate_range=((0, 0) if faithful else (40, 40)),
                        mode=("bilinear", "nearest", "nearest"),
                        padding_mode="border",
                    ),
                    *([] if faithful else [VesselOnlyElasticd(
                        tool_indices=(2, 3, 4), probability=elastic_probability,
                        magnitude_range=elastic_magnitude,
                    )]),
                    FundusPhotometricd(augmentation_profile),
                    *([NNUNetV2LowResolutiond(.25)] if faithful else []),
                    RandGaussianSmoothd(
                        keys=("input",),
                        prob={"hard": .15, "nnunet_v2": .3}[augmentation_profile],
                        sigma_x=(.25, 1.), sigma_y=(.25, 1.),
                    ),
                ])
            return Compose(transforms)
        self.transforms = {
            "weighted": make_transform(), "tool": make_transform(0.),
            "major_vessel": make_transform(.30, (4., 8.)),
            "thin_vessel": make_transform(.60, (8., 14.)),
            "context": make_transform(.20, (4., 8.)),
        }

    def __len__(self) -> int:
        return len(self.indices) * self.samples_per_case

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[self.indices[index % len(self.indices)]]
        target = sample["target"]
        category = "weighted"
        if self.sampling_regime == "structured":
            category = self.categories[(index // len(self.indices)) % len(self.categories)]
        sampling_weight = self._sampling_weight(target, category)
        transformed = self.transforms[category]({
            "input": sample["input"], "target": target,
            "valid": sample["valid"], "sampling_weight": sampling_weight,
        })[0]
        return {
            "input": transformed["input"].float().clamp(0, 1),
            "target": transformed["target"].float().clamp(0, 1),
            "valid": (transformed["valid"] >= .5).float(),
            "case_id": sample["case_id"], "scenario": sample["scenario"],
            "crop_category": category,
        }

    @staticmethod
    def _sampling_weight(target, category):
        shape = target.shape[-2:]
        if category == "weighted":
            weight = np.full(shape, .05, dtype=np.float32)
            weight += 4. * target[0] + target[1] + 3. * np.max(target[2:], axis=0)
            return weight[None]
        vessel = (target[0] >= .5).astype(np.uint8)
        tools = np.max(target[2:], axis=0) >= .5
        if category == "tool":
            focus = tools
        elif category in {"thin_vessel", "major_vessel"} and vessel.any():
            distance = cv2.distanceTransform(vessel, cv2.DIST_L2, 5)
            ridge = distance >= (cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 1e-4)
            focus = ridge & (distance <= 3. if category == "thin_vessel" else distance >= 5.)
            if not focus.any():
                focus = vessel.astype(bool)
        else:
            focus = np.ones(shape, dtype=bool)
        if not focus.any():
            focus = vessel.astype(bool) if vessel.any() else np.ones(shape, dtype=bool)
        # A tiny non-zero fallback keeps MONAI valid while making the requested
        # category overwhelmingly likely to determine the crop centre.
        return (np.full(shape, 1e-6, np.float32) + focus.astype(np.float32))[None]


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


class InMemoryNativeOCTProjectionDataset(Sequence):
    """En-face OCT projections supervised by the volume's native labels.

    Each non-background integer label is converted into an independent binary
    channel and collapsed along the anatomical axial axis. Consequently, two
    structures at different depths may legitimately overlap in the resulting
    2D multilabel target. Both inputs and targets stay on the native en-face
    grid and are cached in RAM; raw OCT and segmentation volumes are discarded
    after construction.
    """

    DEFAULT_PROJECTIONS = InMemoryOCTProjectionDataset.DEFAULT_PROJECTIONS

    def __init__(
        self,
        raw_root: str | Path,
        *,
        label_ids: Sequence[int] | None = None,
        background_label: int = 0,
        projection_specs: tuple[ProjectionSpec, ...] | None = None,
        cache_dtype: np.dtype | type = np.float16,
        case_ids: Sequence[str] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.background_label = int(background_label)
        self.projection_specs = tuple(projection_specs or self.DEFAULT_PROJECTIONS)
        if not self.projection_specs:
            raise ValueError("at least one OCT projection is required")
        self.cache_dtype = np.dtype(cache_dtype)
        selected_case_ids = None if case_ids is None else set(case_ids)
        references = tuple(
            reference for reference in self.raw.references
            if self._segmentation_paths(reference)
            and (selected_case_ids is None or reference.case_id in selected_case_ids)
        )
        if not references:
            raise ValueError("no OCT cases with native Segmentation slices were found")
        requested_labels = None if label_ids is None else tuple(int(value) for value in label_ids)
        if requested_labels is not None:
            self._validate_label_ids(requested_labels)
        discovered: set[int] = set()
        pending: list[tuple[str, str, np.ndarray, dict[int, np.ndarray]]] = []
        total = len(references)
        for index, reference in enumerate(references, start=1):
            case = self.raw.load(reference)
            paths = self._segmentation_paths(reference)
            if len(paths) != case.oct_volume.shape[0]:
                raise ValueError(
                    f"segmentation/OCT slice count mismatch for {case.case_id}: "
                    f"{len(paths)} != {case.oct_volume.shape[0]}"
                )
            segmentation = np.stack([self._load_label_slice(path) for path in paths])
            if segmentation.shape != case.oct_volume.shape:
                raise ValueError(
                    f"segmentation/OCT shape mismatch for {case.case_id}: "
                    f"{segmentation.shape} != {case.oct_volume.shape}"
                )
            channels = np.stack([
                ProjectionGenerator(specification).generate(case).image
                for specification in self.projection_specs
            ])
            present = set(int(value) for value in np.unique(segmentation))
            present.discard(self.background_label)
            discovered.update(present)
            active_labels = present if requested_labels is None else set(requested_labels)
            targets = {
                label: np.any(segmentation == label, axis=case.geometry.axial_axis)
                for label in active_labels
            }
            target_shape = tuple(
                size for axis, size in enumerate(segmentation.shape)
                if axis != case.geometry.axial_axis
            )
            if channels.shape[1:] != target_shape:
                raise ValueError(
                    f"projection/native-label grid mismatch for {case.case_id}: "
                    f"{channels.shape[1:]} != {target_shape}"
                )
            pending.append((
                case.case_id, str(case.metadata["scenario"]),
                np.ascontiguousarray(channels, dtype=self.cache_dtype), targets,
            ))
            if progress is not None:
                progress(index, total, case.case_id)

        self.label_ids = requested_labels or tuple(sorted(discovered))
        self._validate_label_ids(self.label_ids)
        self.class_names = tuple(f"label_{value}" for value in self.label_ids)
        self._samples: list[CachedProjectionSample] = []
        for case_id, scenario, channels, targets in pending:
            target = np.stack([
                targets.get(label, np.zeros(channels.shape[1:], dtype=bool))
                for label in self.label_ids
            ])
            valid = np.ones((1, *target.shape[1:]), dtype=np.float32)
            self._samples.append(CachedProjectionSample(
                case_id=case_id, scenario=scenario, input=channels,
                target=np.ascontiguousarray(target, dtype=self.cache_dtype),
                valid=np.ascontiguousarray(valid, dtype=self.cache_dtype),
            ))
        self.case_ids = tuple(sample.case_id for sample in self._samples)

    def _validate_label_ids(self, label_ids: Sequence[int]) -> None:
        if not label_ids:
            raise ValueError("native OCT label set is empty")
        if len(set(label_ids)) != len(label_ids):
            raise ValueError("native OCT label IDs must be unique")
        if self.background_label in label_ids:
            raise ValueError("background_label cannot also be a foreground label")

    @staticmethod
    def _segmentation_paths(reference) -> tuple[Path, ...]:
        return tuple(sorted((reference.volume_dir / "Segmentation").glob("*.png")))

    @staticmethod
    def _load_label_slice(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8)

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
