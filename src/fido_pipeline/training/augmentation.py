"""GPU-friendly joint augmentation for OCT en-face segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


ProjectionInputMode = Literal["all", "mean_repeated", "std_repeated", "max_repeated"]


@dataclass(frozen=True, slots=True)
class SharedGeometricAugmentationConfiguration:
    """Single spatial policy shared by every modality and semantic task."""

    horizontal_flip_probability: float = .5
    vertical_flip_probability: float = .5
    maximum_rotation_degrees: float = 180.
    scale_range: tuple[float, float] = (.9, 1.1)
    maximum_translation_fraction: float = .05
    vessel_elastic_probability: float = .40
    vessel_elastic_control_shape: tuple[int, int] = (8, 8)
    vessel_maximum_displacement_px_at_512: float = 30.
    vessel_elastic_radius_fraction_range: tuple[float, float] = (.12, .25)


SHARED_GEOMETRY = SharedGeometricAugmentationConfiguration()


def apply_projection_mode(image: torch.Tensor, mode: ProjectionInputMode) -> torch.Tensor:
    # Channel order here is tied to the "mean_std_max" projection preset
    # (see OCT_PROJECTION_PRESETS in datasets.py): channel 0 = mean, 1 = std,
    # 2 = max. If the configured preset ever changes, these names/indices
    # need to be revisited together with it.
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("projection input must have shape Bx3xHxW")
    indices = {"mean_repeated": 0, "std_repeated": 1, "max_repeated": 2}
    if mode == "all":
        return image
    if mode not in indices:
        raise ValueError(f"unknown projection input mode: {mode}")
    channel = image[:, indices[mode]:indices[mode] + 1]
    return channel.expand(-1, 3, -1, -1)


@dataclass(frozen=True, slots=True)
class OCTAugmentationConfiguration:
    output_shape: tuple[int, int] = (512, 512)
    projection_mode_probabilities: tuple[float, float, float, float] = (.70, .10, .10, .10)
    horizontal_flip_probability: float = SHARED_GEOMETRY.horizontal_flip_probability
    vertical_flip_probability: float = SHARED_GEOMETRY.vertical_flip_probability
    maximum_rotation_degrees: float = SHARED_GEOMETRY.maximum_rotation_degrees
    scale_range: tuple[float, float] = SHARED_GEOMETRY.scale_range
    maximum_translation_fraction: float = SHARED_GEOMETRY.maximum_translation_fraction
    elastic_probability: float = SHARED_GEOMETRY.vessel_elastic_probability
    maximum_elastic_displacement_px: float = SHARED_GEOMETRY.vessel_maximum_displacement_px_at_512
    elastic_control_shape: tuple[int, int] = SHARED_GEOMETRY.vessel_elastic_control_shape
    elastic_radius_fraction_range: tuple[float, float] = SHARED_GEOMETRY.vessel_elastic_radius_fraction_range
    brightness_probability: float = .30
    brightness_range: tuple[float, float] = (.8, 1.2)
    contrast_probability: float = .30
    contrast_range: tuple[float, float] = (.8, 1.2)
    gamma_probability: float = .30
    gamma_range: tuple[float, float] = (.7, 1.5)
    noise_probability: float = .20
    maximum_noise_std: float = .025
    blur_probability: float = .15
    blur_sigma_range: tuple[float, float] = (.25, 1.)
    stripe_probability: float = .20
    maximum_stripe_amplitude: float = .04
    speckle_probability: float = .20
    maximum_speckle_strength: float = .05
    photometric_identity_probability: float = .15

    def __post_init__(self) -> None:
        if len(self.projection_mode_probabilities) != 4:
            raise ValueError("four projection-mode probabilities are required")
        if abs(sum(self.projection_mode_probabilities) - 1) > 1e-6:
            raise ValueError("projection-mode probabilities must sum to one")
        if min(self.projection_mode_probabilities) < 0:
            raise ValueError("projection-mode probabilities cannot be negative")
        if not 0 <= self.photometric_identity_probability <= 1:
            raise ValueError("photometric_identity_probability must lie in [0, 1]")


class OCTSegmentationAugmentation(nn.Module):
    """Joint geometry plus input-only OCT intensity/artifact perturbations."""

    MODES: tuple[ProjectionInputMode, ...] = (
        "all", "mean_repeated", "std_repeated", "max_repeated",
    )

    def __init__(self, configuration: OCTAugmentationConfiguration | None = None) -> None:
        super().__init__()
        self.configuration = configuration or OCTAugmentationConfiguration()

    def forward(self, image, target, valid):
        configuration = self.configuration
        shape = configuration.output_shape
        image = F.interpolate(image, size=shape, mode="bilinear", align_corners=False)
        target = F.interpolate(target, size=shape, mode="bilinear", align_corners=False)
        valid = F.interpolate(valid, size=shape, mode="nearest")
        image = self._sample_projection_modes(image)
        grid = self._geometric_grid(image)
        # Reflection can mirror a peripheral instrument back into the FOV.
        # Constant padding plus the transformed validity mask avoids inventing
        # anatomy or curved tool fragments at image boundaries.
        image = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        target = F.grid_sample(target, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        valid = F.grid_sample(valid, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        image = self._photometric(image)
        return image.clamp(0, 1), target.clamp(0, 1), (valid >= .5).to(valid.dtype)

    def _sample_projection_modes(self, image):
        probabilities = image.new_tensor(self.configuration.projection_mode_probabilities)
        choices = torch.multinomial(probabilities, image.shape[0], replacement=True)
        result = image.clone()
        for choice, mode in enumerate(self.MODES[1:], start=1):
            selected = choices == choice
            if selected.any():
                result[selected] = apply_projection_mode(result[selected], mode)
        return result

    def _geometric_grid(self, image):
        cfg = self.configuration
        batch, _, height, width = image.shape
        device, dtype = image.device, image.dtype
        angle = (torch.rand(batch, device=device, dtype=dtype) * 2 - 1) * (
            cfg.maximum_rotation_degrees * torch.pi / 180
        )
        scale = self._uniform(batch, *cfg.scale_range, image=image)
        horizontal = torch.where(
            torch.rand(batch, device=device) < cfg.horizontal_flip_probability, -1., 1.
        ).to(dtype)
        vertical = torch.where(
            torch.rand(batch, device=device) < cfg.vertical_flip_probability, -1., 1.
        ).to(dtype)
        cosine, sine = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.zeros((batch, 2, 3), device=device, dtype=dtype)
        theta[:, 0, 0] = cosine * horizontal
        theta[:, 0, 1] = -sine * vertical
        theta[:, 1, 0] = sine * horizontal
        theta[:, 1, 1] = cosine * vertical
        theta[:, :, 2] = (
            torch.rand((batch, 2), device=device, dtype=dtype) * 2 - 1
        ) * (2 * cfg.maximum_translation_fraction)
        grid = F.affine_grid(theta, image.shape, align_corners=False)
        if cfg.elastic_probability > 0 and cfg.maximum_elastic_displacement_px > 0:
            active = (torch.rand(batch, device=device) < cfg.elastic_probability).to(dtype)
            displacement = torch.rand(
                (batch, 2, *cfg.elastic_control_shape), device=device, dtype=dtype,
            ) * 2 - 1
            displacement = F.interpolate(displacement, size=(height, width), mode="bicubic", align_corners=False)
            displacement = displacement.clamp(-1, 1)
            # Local Gaussian support prevents a single draw from bending the
            # complete vascular tree. Radius is relative to the shorter axis.
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, height, device=device, dtype=dtype),
                torch.linspace(-1, 1, width, device=device, dtype=dtype),
                indexing="ij",
            )
            center = torch.rand((batch, 2), device=device, dtype=dtype) * 1.4 - .7
            radius_fraction = self._uniform(
                batch, *cfg.elastic_radius_fraction_range, image=image,
            )
            radius = 2 * radius_fraction
            envelope = torch.exp(-(
                (xx[None] - center[:, 0, None, None]).square()
                + (yy[None] - center[:, 1, None, None]).square()
            ) / (2 * radius[:, None, None].square().clamp_min(1e-6)))
            displacement *= envelope[:, None]
            displacement[:, 0] *= 2 * cfg.maximum_elastic_displacement_px / width
            displacement[:, 1] *= 2 * cfg.maximum_elastic_displacement_px / height
            grid = grid + displacement.permute(0, 2, 3, 1) * active[:, None, None, None]
        return grid

    def _photometric(self, image):
        cfg = self.configuration
        batch = image.shape[0]
        original = image
        brightness = self._uniform(batch, *cfg.brightness_range, image=image)
        brightness = torch.where(
            torch.rand(batch, device=image.device) < cfg.brightness_probability,
            brightness, torch.ones_like(brightness),
        )[:, None, None, None]
        contrast = self._uniform(batch, *cfg.contrast_range, image=image)
        contrast = torch.where(
            torch.rand(batch, device=image.device) < cfg.contrast_probability,
            contrast, torch.ones_like(contrast),
        )[:, None, None, None]
        gamma = self._uniform(batch, *cfg.gamma_range, image=image)
        gamma = torch.where(
            torch.rand(batch, device=image.device) < cfg.gamma_probability,
            gamma, torch.ones_like(gamma),
        )[:, None, None, None]
        mean = image.mean(dim=(-2, -1), keepdim=True)
        image = ((image - mean) * contrast + mean) * brightness
        image = image.clamp(1e-5, 1).pow(gamma)
        noise_active = (torch.rand(batch, device=image.device) < cfg.noise_probability).to(image.dtype)
        noise_std = torch.rand(batch, device=image.device, dtype=image.dtype) * cfg.maximum_noise_std
        image = image + torch.randn_like(image) * (noise_active * noise_std)[:, None, None, None]
        speckle_active = (torch.rand(batch, device=image.device) < cfg.speckle_probability).to(image.dtype)
        speckle_strength = torch.rand(batch, device=image.device, dtype=image.dtype) * cfg.maximum_speckle_strength
        image = image + image * torch.randn_like(image) * (
            speckle_active * speckle_strength
        )[:, None, None, None]
        blur_active = torch.rand(batch, device=image.device) < cfg.blur_probability
        if blur_active.any():
            from torchvision.transforms.functional import gaussian_blur
            sigma = float(torch.empty((), device=image.device).uniform_(*cfg.blur_sigma_range))
            blurred = gaussian_blur(image, kernel_size=[5, 5], sigma=[sigma, sigma])
            image = torch.where(blur_active[:, None, None, None], blurred, image)
        stripe_active = (torch.rand(batch, device=image.device) < cfg.stripe_probability).to(image.dtype)
        stripes = torch.randn((batch, 1, 16, 1), device=image.device, dtype=image.dtype)
        stripes = F.interpolate(stripes, size=image.shape[-2:], mode="bilinear", align_corners=False)
        stripes = stripes / stripes.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        amplitude = torch.rand(batch, device=image.device, dtype=image.dtype) * cfg.maximum_stripe_amplitude
        image = image + stripes * (stripe_active * amplitude)[:, None, None, None]
        preserve = (
            torch.rand(batch, device=image.device) < cfg.photometric_identity_probability
        )
        return torch.where(preserve[:, None, None, None], original, image)

    @staticmethod
    def _uniform(batch, low, high, *, image):
        return torch.rand(batch, device=image.device, dtype=image.dtype) * (high - low) + low


@dataclass(frozen=True, slots=True)
class FundusAugmentationConfiguration(OCTAugmentationConfiguration):
    """Strong joint geometry and RGB perturbations for microscope images."""

    projection_mode_probabilities: tuple[float, float, float, float] = (1., 0., 0., 0.)
    brightness_range: tuple[float, float] = (.8, 1.2)
    contrast_range: tuple[float, float] = (.8, 1.2)
    gamma_range: tuple[float, float] = (.7, 1.5)
    noise_probability: float = .20
    maximum_noise_std: float = .03
    blur_probability: float = .15
    stripe_probability: float = 0.0
    maximum_stripe_amplitude: float = 0.0
    speckle_probability: float = 0.0
    maximum_speckle_strength: float = 0.0
    color_gain_range: tuple[float, float] = (.85, 1.15)


class FundusSegmentationAugmentation(OCTSegmentationAugmentation):
    """CF augmentation without OCT channel repetition or stripe artifacts."""

    def __init__(self, configuration: FundusAugmentationConfiguration | None = None) -> None:
        super().__init__(configuration or FundusAugmentationConfiguration())

    def _sample_projection_modes(self, image):
        return image

    def _photometric(self, image):
        image = super()._photometric(image)
        low, high = self.configuration.color_gain_range
        gains = self._uniform(image.shape[0] * image.shape[1], low, high, image=image)
        gains = gains.reshape(image.shape[0], image.shape[1], 1, 1)
        return image * gains
