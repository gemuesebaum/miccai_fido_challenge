"""GPU-friendly joint augmentation for OCT en-face segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


ProjectionInputMode = Literal["all", "std_repeated", "mean_repeated", "p10_repeated"]


def apply_projection_mode(image: torch.Tensor, mode: ProjectionInputMode) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("projection input must have shape Bx3xHxW")
    indices = {"std_repeated": 0, "mean_repeated": 1, "p10_repeated": 2}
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
    horizontal_flip_probability: float = .5
    vertical_flip_probability: float = .5
    maximum_rotation_degrees: float = 180.0
    scale_range: tuple[float, float] = (.9, 1.1)
    maximum_translation_fraction: float = .05
    elastic_probability: float = .25
    maximum_elastic_displacement_px: float = 6.0
    elastic_control_shape: tuple[int, int] = (8, 8)
    brightness_range: tuple[float, float] = (.8, 1.2)
    contrast_range: tuple[float, float] = (.8, 1.2)
    gamma_range: tuple[float, float] = (.7, 1.5)
    noise_probability: float = .25
    maximum_noise_std: float = .025
    blur_probability: float = .15
    stripe_probability: float = .20
    maximum_stripe_amplitude: float = .04

    def __post_init__(self) -> None:
        if len(self.projection_mode_probabilities) != 4:
            raise ValueError("four projection-mode probabilities are required")
        if abs(sum(self.projection_mode_probabilities) - 1) > 1e-6:
            raise ValueError("projection-mode probabilities must sum to one")
        if min(self.projection_mode_probabilities) < 0:
            raise ValueError("projection-mode probabilities cannot be negative")


class OCTSegmentationAugmentation(nn.Module):
    """Joint geometry plus input-only OCT intensity/artifact perturbations."""

    MODES: tuple[ProjectionInputMode, ...] = (
        "all", "std_repeated", "mean_repeated", "p10_repeated",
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
        image = F.grid_sample(image, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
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
            displacement[:, 0] *= 2 * cfg.maximum_elastic_displacement_px / width
            displacement[:, 1] *= 2 * cfg.maximum_elastic_displacement_px / height
            grid = grid + displacement.permute(0, 2, 3, 1) * active[:, None, None, None]
        return grid

    def _photometric(self, image):
        cfg = self.configuration
        batch = image.shape[0]
        brightness = self._uniform(batch, *cfg.brightness_range, image=image)[:, None, None, None]
        contrast = self._uniform(batch, *cfg.contrast_range, image=image)[:, None, None, None]
        gamma = self._uniform(batch, *cfg.gamma_range, image=image)[:, None, None, None]
        mean = image.mean(dim=(-2, -1), keepdim=True)
        image = ((image - mean) * contrast + mean) * brightness
        image = image.clamp(1e-5, 1).pow(gamma)
        noise_active = (torch.rand(batch, device=image.device) < cfg.noise_probability).to(image.dtype)
        noise_std = torch.rand(batch, device=image.device, dtype=image.dtype) * cfg.maximum_noise_std
        image = image + torch.randn_like(image) * (noise_active * noise_std)[:, None, None, None]
        blur_active = torch.rand(batch, device=image.device) < cfg.blur_probability
        if blur_active.any():
            blurred = F.avg_pool2d(image, 3, stride=1, padding=1)
            image = torch.where(blur_active[:, None, None, None], blurred, image)
        stripe_active = (torch.rand(batch, device=image.device) < cfg.stripe_probability).to(image.dtype)
        stripes = torch.randn((batch, 1, 16, 1), device=image.device, dtype=image.dtype)
        stripes = F.interpolate(stripes, size=image.shape[-2:], mode="bilinear", align_corners=False)
        stripes = stripes / stripes.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        amplitude = torch.rand(batch, device=image.device, dtype=image.dtype) * cfg.maximum_stripe_amplitude
        return image + stripes * (stripe_active * amplitude)[:, None, None, None]

    @staticmethod
    def _uniform(batch, low, high, *, image):
        return torch.rand(batch, device=image.device, dtype=image.dtype) * (high - low) + low


@dataclass(frozen=True, slots=True)
class FundusAugmentationConfiguration(OCTAugmentationConfiguration):
    """Strong joint geometry and RGB perturbations for microscope images."""

    projection_mode_probabilities: tuple[float, float, float, float] = (1., 0., 0., 0.)
    scale_range: tuple[float, float] = (.85, 1.18)
    maximum_translation_fraction: float = .08
    elastic_probability: float = .30
    maximum_elastic_displacement_px: float = 7.0
    brightness_range: tuple[float, float] = (.75, 1.25)
    contrast_range: tuple[float, float] = (.75, 1.25)
    gamma_range: tuple[float, float] = (.65, 1.5)
    noise_probability: float = .30
    maximum_noise_std: float = .03
    blur_probability: float = .20
    stripe_probability: float = 0.0
    maximum_stripe_amplitude: float = 0.0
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
