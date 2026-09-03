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
from .semantic_mask_cache import SemanticMaskCache
from .augmentation import SHARED_GEOMETRY, apply_projection_mode


OCT_PROJECTION_PRESETS = {
    "std_mean_p10": (
        ProjectionSpec("full_std", "std"), ProjectionSpec("full_mean", "mean"),
        ProjectionSpec("p10_shadow", "percentile", percentile=10, invert=True),
    ),
    "mean_std_max": (
        ProjectionSpec("full_mean", "mean"), ProjectionSpec("full_std", "std"),
        ProjectionSpec("full_max", "max"),
    ),
    "mean_std_slab50_75": (
        ProjectionSpec("full_mean", "mean"), ProjectionSpec("full_std", "std"),
        ProjectionSpec("slab_50_75_mean", "mean", .50, .75),
    ),
    "std_max_slab50_75": (
        ProjectionSpec("full_std", "std"), ProjectionSpec("full_max", "max"),
        ProjectionSpec("slab_50_75_mean", "mean", .50, .75),
    ),
}


def oct_projection_preset(name: str) -> tuple[ProjectionSpec, ...]:
    try:
        return OCT_PROJECTION_PRESETS[name]
    except KeyError as error:
        raise ValueError(
            f"unknown OCT projection preset {name!r}; choose from {tuple(OCT_PROJECTION_PRESETS)}"
        ) from error


def oct_projection_specs_from_names(names: Sequence[str]) -> tuple[ProjectionSpec, ...]:
    available = {
        spec.name: spec for preset in OCT_PROJECTION_PRESETS.values() for spec in preset
    }
    try:
        return tuple(available[name] for name in names)
    except KeyError as error:
        raise ValueError(f"unknown stored OCT projection channel: {error.args[0]}") from error


class VesselOnlyElasticd:
    """Apply a smooth, spatially localized elastic warp to vessel samples."""

    def __init__(
        self, *, tool_indices: tuple[int, ...] = (2, 3, 4), probability: float = .30,
        magnitude_range: tuple[float, float] = (4., 8.),
        spacing: tuple[int, int] = (64, 64),
        radius_fraction_range: tuple[float, float] = (.12, .25),
    ) -> None:
        self.tool_indices = tuple(tool_indices)
        self.probability = float(probability)
        self.magnitude_range = tuple(map(float, magnitude_range))
        self.control_shape = tuple(
            max(2, round(512 / max(1, value))) for value in spacing
        )
        self.radius_fraction_range = tuple(map(float, radius_fraction_range))

    def __call__(self, data):
        target = data["target"]
        if any(bool((target[index] >= .5).any()) for index in self.tool_indices):
            return data
        if torch.rand(()) >= self.probability:
            return data
        result = dict(data)
        image = torch.as_tensor(result["input"]).float()
        target = torch.as_tensor(result["target"]).float()
        valid = torch.as_tensor(result["valid"]).float()
        height, width = image.shape[-2:]
        dtype, device = image.dtype, image.device
        coarse = torch.rand((1, 2, *self.control_shape), device=device, dtype=dtype) * 2 - 1
        displacement = torch.nn.functional.interpolate(
            coarse, size=(height, width), mode="bicubic", align_corners=False,
        ).clamp(-1, 1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=device, dtype=dtype),
            torch.linspace(-1, 1, width, device=device, dtype=dtype), indexing="ij",
        )
        center = torch.rand((2,), device=device, dtype=dtype) * 1.4 - .7
        radius = 2 * float(torch.empty(()).uniform_(*self.radius_fraction_range))
        envelope = torch.exp(-(
            (xx - center[0]).square() + (yy - center[1]).square()
        ) / (2 * max(radius * radius, 1e-6)))
        magnitude = float(torch.empty(()).uniform_(*self.magnitude_range))
        displacement[:, 0] *= envelope * (2 * magnitude / width)
        displacement[:, 1] *= envelope * (2 * magnitude / height)
        identity = torch.nn.functional.affine_grid(
            torch.eye(2, 3, device=device, dtype=dtype)[None],
            (1, image.shape[0], height, width), align_corners=False,
        )
        grid = identity + displacement.permute(0, 2, 3, 1)
        for key, value, mode in (
            ("input", image, "bilinear"),
            ("target", target, "nearest"),
            ("valid", valid, "nearest"),
        ):
            result[key] = torch.nn.functional.grid_sample(
                value[None], grid, mode=mode, padding_mode="zeros", align_corners=False,
            )[0]
        return result


class FundusPhotometricd:
    """Camera-oriented RGB augmentation with named strength profiles."""

    PROFILES = {
        "hard": dict(
            intensity=(.30, .20), contrast=(.30, .8, 1.2),
            gamma=(.30, .7, 1.5), gaussian=(.20, .03),
            speckle=(0., 0.), color=(.25, .15), saturation=(.25, .75, 1.25),
            illumination=(.30, .20),
        ),
        # Same as "hard" except stronger Gaussian noise and speckle turned on
        # (previously off for CF, unlike OCT) -- both were conservative
        # enough to risk overfitting to clean synthetic renders. A new named
        # profile rather than editing "hard" in place, so old task reruns
        # using the default stay exactly reproducible.
        "hard_v2": dict(
            intensity=(.30, .20), contrast=(.30, .8, 1.2),
            gamma=(.30, .7, 1.5), gaussian=(.20, .045),
            speckle=(.20, .08), color=(.25, .15), saturation=(.25, .75, 1.25),
            illumination=(.30, .20),
        ),
        "nnunet_v2": dict(
            intensity=(.15, .25), contrast=(.15, .75, 1.25),
            gamma=(.30, .7, 1.5), gaussian=(.30, .20),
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
        probability, low, high = cfg["contrast"]
        if self._draw(probability):
            mean = image.mean(dim=(-2, -1), keepdim=True)
            image = (image - mean) * self._uniform(low, high) + mean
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


class FundusIntensityAugmentationd:
    """Apply the complete intensity block or preserve acquisition intensities.

    The single outer draw is intentional: lowering each transform probability
    independently does not guarantee that the model ever sees an unmodified
    acquisition distribution.
    """

    def __init__(self, profile: str, identity_probability: float = .15) -> None:
        from monai.transforms import Compose, RandGaussianSmoothd

        if not 0 <= identity_probability <= 1:
            raise ValueError("identity_probability must lie in [0, 1]")
        self.identity_probability = float(identity_probability)
        transforms = [FundusPhotometricd(profile)]
        if profile == "nnunet_v2":
            transforms.append(NNUNetV2LowResolutiond(.25))
        transforms.append(RandGaussianSmoothd(
            keys=("input",), prob={"hard": .15, "hard_v2": .15, "nnunet_v2": .3}[profile],
            sigma_x=(.25, 1.), sigma_y=(.25, 1.),
        ))
        self.transforms = Compose(transforms)

    def __call__(self, data):
        if torch.rand(()) < self.identity_probability:
            return data
        return self.transforms(data)


class OCTProjectionModed:
    """Per-sample CPU version of apply_projection_mode (single-item, not batched).

    With the configured probabilities, replaces all 3 projection channels
    with one of them repeated 3x -- forces the network to not rely on always
    having every projection, since real projection quality/reliability can
    vary case to case. See apply_projection_mode's docstring for the channel
    order this is coupled to (mean_std_max preset: mean, std, max).
    """

    MODES: tuple[str, ...] = ("all", "mean_repeated", "std_repeated", "max_repeated")

    def __init__(self, probabilities: tuple[float, float, float, float] = (.70, .10, .10, .10)) -> None:
        if len(probabilities) != 4 or abs(sum(probabilities) - 1) > 1e-6:
            raise ValueError("four projection-mode probabilities summing to one are required")
        self.probabilities = tuple(map(float, probabilities))

    def __call__(self, data):
        image = torch.as_tensor(data["input"]).float()
        if image.shape[0] != 3:
            return data
        mode = self.MODES[int(torch.multinomial(torch.tensor(self.probabilities), 1))]
        if mode == "all":
            return data
        result = dict(data)
        result["input"] = apply_projection_mode(image[None], mode)[0]
        return result


class OCTPhotometricd:
    """OCT-oriented intensity/artifact augmentation (not RGB photography terms)."""

    def __init__(
        self, *,
        brightness_probability: float = .30, brightness_range: tuple[float, float] = (.8, 1.2),
        contrast_probability: float = .30, contrast_range: tuple[float, float] = (.8, 1.2),
        gamma_probability: float = .30, gamma_range: tuple[float, float] = (.7, 1.5),
        noise_probability: float = .20, maximum_noise_std: float = .045,
        speckle_probability: float = .20, maximum_speckle_strength: float = .08,
        stripe_probability: float = .20, maximum_stripe_amplitude: float = .04,
    ) -> None:
        self.brightness_probability = float(brightness_probability)
        self.brightness_range = tuple(map(float, brightness_range))
        self.contrast_probability = float(contrast_probability)
        self.contrast_range = tuple(map(float, contrast_range))
        self.gamma_probability = float(gamma_probability)
        self.gamma_range = tuple(map(float, gamma_range))
        self.noise_probability = float(noise_probability)
        self.maximum_noise_std = float(maximum_noise_std)
        self.speckle_probability = float(speckle_probability)
        self.maximum_speckle_strength = float(maximum_speckle_strength)
        self.stripe_probability = float(stripe_probability)
        self.maximum_stripe_amplitude = float(maximum_stripe_amplitude)

    def __call__(self, data):
        result = dict(data)
        image = torch.as_tensor(result["input"]).float()
        if self._draw(self.contrast_probability):
            mean = image.mean(dim=(-2, -1), keepdim=True)
            image = (image - mean) * self._uniform(*self.contrast_range) + mean
        if self._draw(self.brightness_probability):
            image = image * self._uniform(*self.brightness_range)
        if self._draw(self.gamma_probability):
            image = image.clamp(1e-5, 1).pow(self._uniform(*self.gamma_range))
        if self._draw(self.noise_probability):
            std = float(torch.empty(()).uniform_(0, self.maximum_noise_std))
            image = image + torch.randn_like(image) * std
        if self._draw(self.speckle_probability):
            strength = float(torch.empty(()).uniform_(0, self.maximum_speckle_strength))
            image = image + image * torch.randn_like(image) * strength
        if self._draw(self.stripe_probability):
            height, width = image.shape[-2:]
            stripes = torch.randn(1, 16, 1)
            stripes = torch.nn.functional.interpolate(
                stripes[None], size=(height, width), mode="bilinear", align_corners=False,
            )[0]
            stripes = stripes / stripes.std().clamp_min(1e-6)
            amplitude = float(torch.empty(()).uniform_(0, self.maximum_stripe_amplitude))
            image = image + stripes * amplitude
        result["input"] = image.clamp(0, 1)
        return result

    @staticmethod
    def _draw(probability):
        return bool(torch.rand(()) < probability)

    @staticmethod
    def _uniform(low, high):
        return float(torch.empty(()).uniform_(low, high))


class OCTIntensityAugmentationd:
    """Apply the complete OCT intensity block or preserve acquisition intensities.

    Mirrors FundusIntensityAugmentationd's single-outer-draw identity gate:
    lowering each transform's own probability doesn't guarantee the model
    ever sees a genuinely unmodified acquisition.
    """

    def __init__(
        self, *, identity_probability: float = .15,
        projection_mode_probabilities: tuple[float, float, float, float] = (.70, .10, .10, .10),
    ) -> None:
        from monai.transforms import Compose, RandGaussianSmoothd

        if not 0 <= identity_probability <= 1:
            raise ValueError("identity_probability must lie in [0, 1]")
        self.identity_probability = float(identity_probability)
        self.transforms = Compose([
            OCTProjectionModed(projection_mode_probabilities),
            OCTPhotometricd(),
            RandGaussianSmoothd(keys=("input",), prob=.15, sigma_x=(.25, 1.), sigma_y=(.25, 1.)),
        ])

    def __call__(self, data):
        if torch.rand(()) < self.identity_probability:
            return data
        return self.transforms(data)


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
        projection_cache: str | Path | None = None,
        semantic_mask_cache: str | Path | None = None,
        cache_shape: tuple[int, int] | None = None,
        case_ids: Sequence[str] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.projection_cache = None if projection_cache is None else Path(projection_cache)
        self.annotations = RawMicroscopeAnnotationReader()
        cached = (
            SemanticMaskCache.load(semantic_mask_cache)
            if semantic_mask_cache is not None else None
        )
        cached_by_id = (
            {case_id: cached.masks[index] for index, case_id in enumerate(cached.case_ids)}
            if cached is not None else {}
        )
        self.class_names = cached.class_names if cached is not None else self.annotations.class_names
        self.cache_shape = None if cache_shape is None else tuple(map(int, cache_shape))
        if self.cache_shape is not None and min(self.cache_shape) <= 0:
            raise ValueError("cache_shape must be positive")
        selected_case_ids = None if case_ids is None else set(case_ids)
        references = tuple(
            reference for reference in self.raw.references
            if (
                reference.case_id in cached_by_id
                if cached is not None else self.annotations.available(reference)
            )
            and (selected_case_ids is None or reference.case_id in selected_case_ids)
        )
        if not references:
            raise ValueError("no microscope cases with native annotations were found")
        self._samples: list[CachedFundusSample] = []
        for index, reference in enumerate(references, start=1):
            with Image.open(reference.microscope_path) as source_image:
                microscope_image = np.asarray(source_image.convert("RGB"), dtype=np.uint8)
            target_source = (
                cached_by_id[reference.case_id]
                if cached is not None else self.annotations.load(reference).probability
            )
            if self.cache_shape is None:
                image = microscope_image
                target = target_source
            else:
                height, width = self.cache_shape
                image = cv2.resize(
                    microscope_image, (width, height), interpolation=cv2.INTER_AREA,
                )
                target = _resize_channels(
                    target_source, self.cache_shape, cv2.INTER_NEAREST,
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


class TargetSubsetDataset(Sequence):
    """Expose a named subset of segmentation targets without duplicating images."""

    def __init__(self, dataset: Sequence, class_names: Sequence[str]) -> None:
        available = tuple(dataset.class_names)
        requested = tuple(map(str, class_names))
        missing = tuple(name for name in requested if name not in available)
        if not requested or missing:
            raise ValueError(f"invalid target subset; missing={missing}, available={available}")
        self.dataset = dataset
        self.class_names = requested
        self.indices = tuple(available.index(name) for name in requested)
        self.case_ids = dataset.case_ids
        self.cache_shape = getattr(dataset, "cache_shape", None)

        # Preserve non-target metadata required by modality-specific trainers.
        # This wrapper changes only target channels; the input representation
        # and its channel semantics remain those of the wrapped dataset.
        if hasattr(dataset, "projection_names"):
            self.projection_names = dataset.projection_names
        if hasattr(dataset, "label_ids"):
            self.label_ids = dataset.label_ids

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        sample = dict(self.dataset[index])
        sample["target"] = sample["target"][list(self.indices)]
        return sample

    @property
    def cache_bytes(self) -> int:
        return self.dataset.cache_bytes


class TipZoomCropd:
    """With probability p, zoom into the tool tip instead of the full frame.

    Full-frame tool training (``preserve_full_frame=True``) never crops, so
    the network only ever sees instruments at their native, often small,
    pixel size. This purely additive augmentation occasionally crops a
    smaller native-resolution window around the tool pixel farthest from
    wherever the object meets the frame border -- the same tip proxy used by
    the tip-weighted loss term in ``losses.py`` -- then upsamples it back to
    the full frame size, giving the network extra high-effective-resolution
    tip exposure without ever replacing full-frame supervision outright.
    """

    def __init__(
        self, keys: tuple[str, ...], tool_indices: tuple[int, ...], *,
        probability: float = 0., crop_size: int = 384,
    ) -> None:
        self.keys = tuple(keys)
        self.tool_indices = tuple(tool_indices)
        self.probability = float(probability)
        self.crop_size = int(crop_size)

    def __call__(self, data):
        if not self.tool_indices or self.probability <= 0:
            return data
        if torch.rand(()) >= self.probability:
            return data
        target = data["target"]
        target_np = target.numpy() if torch.is_tensor(target) else np.asarray(target)
        tool_mask = target_np[list(self.tool_indices)].max(axis=0) >= .5
        if not tool_mask.any():
            return data
        height, width = tool_mask.shape
        crop_size = min(self.crop_size, height, width)
        ys, xs = np.nonzero(tool_mask)
        # Nearest-to-border point = presumed handle/entry end; the point
        # farthest from it is the tip-side extremal end of the object.
        border_distance = np.minimum(np.minimum(ys, height - 1 - ys), np.minimum(xs, width - 1 - xs))
        anchor = np.argmin(border_distance)
        distances = np.sqrt((ys - ys[anchor]) ** 2 + (xs - xs[anchor]) ** 2)
        tip_index = np.argmax(distances)
        center_y, center_x = int(ys[tip_index]), int(xs[tip_index])
        half = crop_size // 2
        top = int(np.clip(center_y - half, 0, height - crop_size))
        left = int(np.clip(center_x - half, 0, width - crop_size))
        result = dict(data)
        for key in self.keys:
            source = data[key]
            is_tensor = torch.is_tensor(source)
            array = source.numpy() if is_tensor else np.asarray(source)
            crop = array[..., top:top + crop_size, left:left + crop_size]
            interpolation = cv2.INTER_LINEAR if key == "input" else cv2.INTER_NEAREST
            leading_shape = crop.shape[:-2]
            flattened = crop.reshape(-1, crop.shape[-2], crop.shape[-1])
            resized = np.stack([
                cv2.resize(channel.astype(np.float32), (width, height), interpolation=interpolation)
                for channel in flattened
            ]).reshape(*leading_shape, height, width).astype(array.dtype)
            result[key] = torch.from_numpy(resized) if is_tensor else resized
        return result


class MONAIFundusPatchDataset(Sequence):
    """Class-aware native-resolution fundus patches using MONAI transforms."""

    def __init__(
        self, dataset: Sequence, indices: Sequence[int], *,
        patch_shape: tuple[int, int] = (512, 512),
        samples_per_case: int = 1,
        augment: bool = True,
        augmentation_profile: str = "hard",
        sampling_regime: str = "weighted",
        photometric_identity_probability: float = .15,
        preserve_full_frame: bool = False,
        vessel_elastic_probability: float | None = None,
        vessel_minimum_displacement_px: float = 0.,
        vessel_maximum_displacement_px: float | None = None,
        categories: tuple[str, ...] | None = None,
        tip_zoom_probability: float = 0.,
        tip_zoom_crop_size: int = 384,
    ) -> None:
        try:
            from monai.transforms import (
                Compose, EnsureTyped,
                RandAffined, RandFlipd, RandSpatialCropd, RandWeightedCropd,
            )
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "MONAIFundusPatchDataset requires the project's training extra"
            ) from error
        self.dataset = dataset
        self.class_names = tuple(dataset.class_names)
        self.vessel_index = (
            self.class_names.index("vessels") if "vessels" in self.class_names else None
        )
        self.ilm_index = self.class_names.index("ilm") if "ilm" in self.class_names else None
        self.tool_indices = tuple(
            self.class_names.index(name)
            for name in ("forceps", "endoilluminator", "cannula")
            if name in self.class_names
        )
        self.indices = tuple(map(int, indices))
        self.samples_per_case = int(samples_per_case)
        self.sampling_regime = sampling_regime
        self.preserve_full_frame = bool(preserve_full_frame)
        self.tip_zoom_probability = float(tip_zoom_probability)
        self.tip_zoom_crop_size = int(tip_zoom_crop_size)
        # Default preserved exactly for existing tasks/callers. A task that
        # wants a different structured round-robin (e.g. vessel_ilm's
        # ilm-guaranteed vs. vessel-only alternation) passes its own tuple.
        self.categories = categories or ("tool", "major_vessel", "thin_vessel", "context")
        if not self.indices or self.samples_per_case < 1:
            raise ValueError("indices must be non-empty and samples_per_case positive")
        if sampling_regime not in {"random", "weighted", "structured"}:
            raise ValueError("sampling_regime must be random, weighted or structured")
        keys = ("input", "target", "valid")
        geometry = SHARED_GEOMETRY
        elastic_probability = (
            geometry.vessel_elastic_probability
            if vessel_elastic_probability is None else float(vessel_elastic_probability)
        )
        elastic_maximum = (
            geometry.vessel_maximum_displacement_px_at_512
            if vessel_maximum_displacement_px is None
            else float(vessel_maximum_displacement_px)
        )
        def make_transform(category: str):
            transforms = [
                EnsureTyped(keys=(*keys, "sampling_weight"), dtype=None, track_meta=False),
            ]
            if self.preserve_full_frame and self.tip_zoom_probability > 0 and self.tool_indices:
                transforms.append(TipZoomCropd(
                    keys=keys, tool_indices=self.tool_indices,
                    probability=self.tip_zoom_probability, crop_size=self.tip_zoom_crop_size,
                ))
            if not self.preserve_full_frame:
                transforms.append(
                    RandSpatialCropd(keys=keys, roi_size=patch_shape, random_size=False)
                    if category == "random" else
                    RandWeightedCropd(
                        keys=keys, w_key="sampling_weight", spatial_size=patch_shape,
                        num_samples=1,
                    )
                )
            if augment:
                transforms.extend([
                    RandFlipd(keys=keys, prob=geometry.horizontal_flip_probability, spatial_axis=0),
                    RandFlipd(keys=keys, prob=geometry.vertical_flip_probability, spatial_axis=1),
                    RandAffined(
                        keys=keys, prob=1.,
                        rotate_range=(np.deg2rad(geometry.maximum_rotation_degrees),),
                        scale_range=(
                            geometry.scale_range[1] - 1.,
                            geometry.scale_range[1] - 1.,
                        ),
                        translate_range=tuple(
                            round(size * geometry.maximum_translation_fraction)
                            for size in patch_shape
                        ),
                        mode=("bilinear", "nearest", "nearest"),
                        # Border replication stretches instruments that cross
                        # the FOV boundary into curved-looking edge artifacts.
                        # Constant padding keeps geometry honest; `valid` is
                        # transformed with zeros so padded pixels are excluded.
                        padding_mode="zeros",
                    ),
                    *([] if self.vessel_index is None else [VesselOnlyElasticd(
                        # The warp is a single shared grid over the whole crop
                        # (not per-channel), so it must be skipped whenever any
                        # rigid structure -- a tool OR the ilm/fovea landmark --
                        # is present, not just tools.
                        tool_indices=self.tool_indices + (
                            (self.ilm_index,) if self.ilm_index is not None else ()
                        ),
                        probability=elastic_probability,
                        magnitude_range=(float(vessel_minimum_displacement_px), elastic_maximum),
                        spacing=tuple(
                            max(1, round(size / control_points))
                            for size, control_points in zip(
                                patch_shape, geometry.vessel_elastic_control_shape, strict=True,
                            )
                        ),
                        radius_fraction_range=geometry.vessel_elastic_radius_fraction_range,
                    )]),
                    FundusIntensityAugmentationd(
                        augmentation_profile,
                        identity_probability=photometric_identity_probability,
                    ),
                ])
            return Compose(transforms)
        self.transforms = {
            category: make_transform(category)
            for category in ("random", "weighted", *self.categories)
        }

    def __len__(self) -> int:
        return len(self.indices) * self.samples_per_case

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[self.indices[index % len(self.indices)]]
        target = sample["target"]
        category = "random" if self.sampling_regime == "random" else "weighted"
        if self.sampling_regime == "structured":
            category = self.categories[(index // len(self.indices)) % len(self.categories)]
        sampling_weight = self._sampling_weight(target, category)
        transformed = self.transforms[category]({
            "input": sample["input"], "target": target,
            "valid": sample["valid"], "sampling_weight": sampling_weight,
        })
        if isinstance(transformed, list):
            transformed = transformed[0]
        return {
            "input": transformed["input"].float().clamp(0, 1),
            "target": transformed["target"].float().clamp(0, 1),
            "valid": (transformed["valid"] >= .5).float(),
            "case_id": sample["case_id"], "scenario": sample["scenario"],
            "crop_category": category,
        }

    def _sampling_weight(self, target, category):
        shape = target.shape[-2:]
        vessel = (
            (target[self.vessel_index] >= .5).astype(np.uint8)
            if self.vessel_index is not None else np.zeros(shape, np.uint8)
        )
        tools = (
            np.max(target[list(self.tool_indices)], axis=0) >= .5
            if self.tool_indices else np.zeros(shape, bool)
        )
        if category == "random":
            return np.ones((1, *shape), dtype=np.float32)
        if category == "weighted":
            weight = np.full(shape, .05, dtype=np.float32)
            weight += 4. * vessel + 3. * tools
            if self.ilm_index is not None:
                weight += target[self.ilm_index]
            return weight[None]
        if category == "tool":
            focus = tools
        elif category == "ilm":
            # Weighted center-sampling lands anywhere within the ilm blob
            # (not a fixed point), and the RandAffined step after cropping
            # adds further rotation/translation -- so the landmark's position
            # within the crop still varies, it's just guaranteed present.
            focus = (
                (target[self.ilm_index] >= .5) if self.ilm_index is not None
                else np.ones(shape, dtype=bool)
            )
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

    DEFAULT_PROJECTIONS = OCT_PROJECTION_PRESETS["std_mean_p10"]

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
        semantic_mask_cache: str | Path | None = None,
        label_ids: Sequence[int] | None = None,
        background_label: int = 0,
        projection_specs: tuple[ProjectionSpec, ...] | None = None,
        projection_cache: str | Path | None = None,
        cache_dtype: np.dtype | type = np.float16,
        case_ids: Sequence[str] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.raw = FidoDataset(raw_root)
        self.projection_cache = None if projection_cache is None else Path(projection_cache)
        semantic_cache = (
            SemanticMaskCache.load(semantic_mask_cache)
            if semantic_mask_cache is not None else None
        )
        semantic_by_id = (
            {case_id: semantic_cache.masks[index] for index, case_id in enumerate(semantic_cache.case_ids)}
            if semantic_cache is not None else {}
        )
        self.background_label = int(background_label)
        self.projection_specs = tuple(projection_specs or self.DEFAULT_PROJECTIONS)
        if not self.projection_specs:
            raise ValueError("at least one OCT projection is required")
        self.cache_dtype = np.dtype(cache_dtype)
        selected_case_ids = None if case_ids is None else set(case_ids)
        references = tuple(
            reference for reference in self.raw.references
            if (
                reference.case_id in semantic_by_id
                if semantic_cache is not None else self._segmentation_paths(reference)
            )
            and (selected_case_ids is None or reference.case_id in selected_case_ids)
        )
        if not references:
            raise ValueError("no OCT cases with native Segmentation slices were found")
        requested_labels = None if label_ids is None else tuple(int(value) for value in label_ids)
        if requested_labels is not None:
            self._validate_label_ids(requested_labels)
        discovered: set[int] = set()
        pending: list[
            tuple[str, str, np.ndarray, dict[int, np.ndarray] | np.ndarray]
        ] = []
        total = len(references)
        for index, reference in enumerate(references, start=1):
            cached_path = None if self.projection_cache is None else (
                self.projection_cache / reference.scenario / f"{reference.frame_id}.npz"
            )
            if cached_path is not None:
                if not cached_path.is_file():
                    raise FileNotFoundError(f"missing OCT projection cache: {cached_path}")
                with np.load(cached_path, allow_pickle=False) as archive:
                    stored_names = tuple(archive["projection_names"].tolist())
                    stored = archive["projections"]
                requested_names = tuple(spec.name for spec in self.projection_specs)
                try:
                    channels = np.stack([stored[stored_names.index(name)] for name in requested_names])
                except ValueError as error:
                    raise ValueError(
                        f"{cached_path} lacks {requested_names}; available={stored_names}"
                    ) from error
                case_id, scenario = reference.case_id, reference.scenario
            else:
                case = self.raw.load(reference)
                channels = np.stack([
                    ProjectionGenerator(specification).generate(case).image
                    for specification in self.projection_specs
                ])
                case_id, scenario = case.case_id, str(case.metadata["scenario"])
            if semantic_cache is not None:
                target = semantic_by_id[case_id]
                if target.shape[1:] != channels.shape[1:]:
                    raise ValueError(
                        f"projection/semantic-cache grid mismatch for {case_id}: "
                        f"{channels.shape[1:]} != {target.shape[1:]}"
                    )
                pending.append((
                    case_id, scenario,
                    np.ascontiguousarray(channels, dtype=self.cache_dtype),
                    np.ascontiguousarray(target, dtype=bool),
                ))
                if progress is not None:
                    progress(index, total, case_id)
                continue
            if cached_path is not None:
                raise ValueError("projection cache requires semantic_mask_cache")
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

        self.label_ids = None if semantic_cache is not None else (
            requested_labels or tuple(sorted(discovered))
        )
        if self.label_ids is not None:
            self._validate_label_ids(self.label_ids)
        self.class_names = (
            semantic_cache.class_names if semantic_cache is not None
            else tuple(f"label_{value}" for value in self.label_ids)
        )
        self._samples: list[CachedProjectionSample] = []
        for case_id, scenario, channels, targets in pending:
            target = (
                targets if semantic_cache is not None else np.stack([
                    targets.get(label, np.zeros(channels.shape[1:], dtype=bool))
                    for label in self.label_ids
                ])
            )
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


class MONAIOCTAugmentedDataset(Sequence):
    """CPU-worker-parallel MONAI augmentation for OCT en-face training.

    Mirrors MONAIFundusPatchDataset's structure and geometry policy (same
    SHARED_GEOMETRY rotate/scale/translate/flip ranges, same VesselOnlyElasticd
    reused as-is) so the two pipelines look and behave consistently, while
    keeping OCT-specific pieces separate: no cropping (OCT always trains on
    the whole projection), the projection-mode channel-repeat perturbation,
    and OCT-specific intensity/artifact terms (stripe/speckle) instead of
    fundus photography terms (color gain/saturation/illumination).

    This is the CPU counterpart to OCTSegmentationAugmentation (GPU, applied
    batched inside the trainer). That class is left untouched as a fallback --
    select between them with --augmentation-backend.
    """

    def __init__(
        self, dataset: Sequence, indices: Sequence[int], *,
        output_shape: tuple[int, int] = (128, 512),
        augment: bool = True,
        photometric_identity_probability: float = .15,
        projection_mode_probabilities: tuple[float, float, float, float] = (.70, .10, .10, .10),
        vessel_elastic_probability: float | None = None,
        vessel_maximum_displacement_px: float | None = None,
    ) -> None:
        try:
            from monai.transforms import Compose, EnsureTyped, RandAffined, RandFlipd, Resized
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "MONAIOCTAugmentedDataset requires the project's training extra"
            ) from error
        self.dataset = dataset
        self.class_names = tuple(dataset.class_names)
        self.case_ids = tuple(dataset.case_ids[index] for index in indices)
        self.indices = tuple(map(int, indices))
        if not self.indices:
            raise ValueError("indices must be non-empty")
        vessel_index = self.class_names.index("vessels") if "vessels" in self.class_names else None
        ilm_index = self.class_names.index("ilm") if "ilm" in self.class_names else None
        tool_indices = tuple(
            self.class_names.index(name)
            for name in ("forceps", "endoilluminator", "cannula")
            if name in self.class_names
        )
        geometry = SHARED_GEOMETRY
        elastic_probability = (
            geometry.vessel_elastic_probability
            if vessel_elastic_probability is None else float(vessel_elastic_probability)
        )
        elastic_maximum = (
            geometry.vessel_maximum_displacement_px_at_512
            if vessel_maximum_displacement_px is None else float(vessel_maximum_displacement_px)
        )
        keys = ("input", "target", "valid")
        transforms = [
            EnsureTyped(keys=keys, dtype=None, track_meta=False),
            # bilinear for target too (not nearest): matches
            # OCTSegmentationAugmentation's original resize/warp behavior --
            # native OCT targets are treated as soft, not strictly binary.
            Resized(keys=keys, spatial_size=output_shape, mode=("bilinear", "bilinear", "nearest")),
        ]
        if augment:
            transforms.extend([
                RandFlipd(keys=keys, prob=geometry.horizontal_flip_probability, spatial_axis=0),
                RandFlipd(keys=keys, prob=geometry.vertical_flip_probability, spatial_axis=1),
                RandAffined(
                    keys=keys, prob=1.,
                    rotate_range=(np.deg2rad(geometry.maximum_rotation_degrees),),
                    scale_range=(geometry.scale_range[1] - 1., geometry.scale_range[1] - 1.),
                    translate_range=tuple(
                        round(size * geometry.maximum_translation_fraction) for size in output_shape
                    ),
                    mode=("bilinear", "bilinear", "nearest"),
                    padding_mode="zeros",
                ),
                *([] if vessel_index is None else [VesselOnlyElasticd(
                    tool_indices=tool_indices + ((ilm_index,) if ilm_index is not None else ()),
                    probability=elastic_probability,
                    magnitude_range=(0., elastic_maximum),
                    spacing=tuple(
                        max(1, round(size / control_points))
                        for size, control_points in zip(
                            output_shape, geometry.vessel_elastic_control_shape, strict=True,
                        )
                    ),
                    radius_fraction_range=geometry.vessel_elastic_radius_fraction_range,
                )]),
                OCTIntensityAugmentationd(
                    identity_probability=photometric_identity_probability,
                    projection_mode_probabilities=projection_mode_probabilities,
                ),
            ])
        self.transform = Compose(transforms)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[self.indices[index]]
        transformed = self.transform({
            "input": sample["input"], "target": sample["target"], "valid": sample["valid"],
        })
        return {
            "input": transformed["input"].float().clamp(0, 1),
            "target": transformed["target"].float().clamp(0, 1),
            "valid": (transformed["valid"] >= .5).float(),
            "case_id": sample["case_id"], "scenario": sample["scenario"],
        }
