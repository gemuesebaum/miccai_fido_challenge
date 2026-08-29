"""Fixed and learned raw-volume projection paths for OCT segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional

from .convnext_unet import ConvNeXtUNet


class FixedProjectionBank(nn.Module):
    """Differentiable mean, standard-deviation, and dark-shadow projections."""

    def __init__(self, *, depth_dimension: int = 2, dark_percentile: float = 10.0) -> None:
        super().__init__()
        self.depth_dimension = depth_dimension
        if not 0 < dark_percentile < 100:
            raise ValueError("dark_percentile must be in (0,100)")
        self.dark_percentile = float(dark_percentile)

    @staticmethod
    def _unit_range(value):
        minimum = value.amin(dim=(-2, -1), keepdim=True)
        maximum = value.amax(dim=(-2, -1), keepdim=True)
        return (value - minimum) / (maximum - minimum).clamp_min(1e-6)

    def forward(self, volume):
        mean = volume.mean(dim=self.depth_dimension)
        std = volume.std(dim=self.depth_dimension, unbiased=False)
        depth = volume.shape[self.depth_dimension]
        rank = min(depth, max(1, int(round(depth * self.dark_percentile / 100))))
        dark = 1.0 - volume.kthvalue(rank, dim=self.depth_dimension).values
        return torch.cat(tuple(self._unit_range(item) for item in (std, mean, dark)), dim=1)


class LearnedUnidirectionalProjector(nn.Module):
    """Lightweight IPN-style axial reduction preserving lateral resolution."""

    def __init__(self, output_channels: int = 16) -> None:
        super().__init__()
        channels = (1, 4, 8, 12, output_channels)
        blocks = []
        for first, second in zip(channels[:-1], channels[1:], strict=True):
            blocks.append(nn.Sequential(
                nn.Conv3d(first, second, (5, 1, 3), stride=(4, 1, 1), padding=(2, 0, 1), bias=False),
                nn.GroupNorm(min(4, second), second),
                nn.GELU(),
                nn.Conv3d(second, second, (3, 3, 3), padding=1, groups=second, bias=False),
                nn.GroupNorm(min(4, second), second),
                nn.GELU(),
            ))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, volume):
        value = volume
        for block in self.blocks:
            value = block(value)
        return functional.adaptive_avg_pool3d(value, (1, value.shape[-2], value.shape[-1])).squeeze(2)


class _OCTConvNeXtBase(nn.Module):
    def __init__(self, input_channels: int, classes: int, *, pretrained: bool) -> None:
        super().__init__()
        hidden = max(16, input_channels)
        self.adapter = nn.Sequential(
            nn.Conv2d(input_channels, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, hidden), hidden), nn.GELU(),
            nn.Conv2d(hidden, 3, 1), nn.Sigmoid(),
        )
        self.segmenter = ConvNeXtUNet(classes, pretrained=pretrained, normalize_input=True)

    def segment(self, features, output_shape):
        features = functional.interpolate(features, size=output_shape, mode="bilinear", align_corners=False)
        return self.segmenter(self.adapter(features))


class OCTProjectionConvNeXtUNet(_OCTConvNeXtBase):
    """Cheap control using only deterministic raw-volume projections."""

    def __init__(self, classes: int, *, pretrained: bool = True, output_shape=(512, 512)) -> None:
        super().__init__(3, classes, pretrained=pretrained)
        self.projections = FixedProjectionBank()
        self.output_shape = tuple(output_shape)

    def forward(self, volume):
        return self.segment(self.projections(volume), self.output_shape)


class OCTHybridConvNeXtUNet(_OCTConvNeXtBase):
    """Raw learned projection plus fixed-statistic safety path."""

    def __init__(
        self, classes: int, *, pretrained: bool = True,
        learned_channels: int = 16, output_shape=(512, 512),
    ) -> None:
        super().__init__(learned_channels + 3, classes, pretrained=pretrained)
        self.learned = LearnedUnidirectionalProjector(learned_channels)
        self.projections = FixedProjectionBank()
        self.output_shape = tuple(output_shape)

    def forward(self, volume):
        learned = self.learned(volume)
        fixed = self.projections(volume)
        return self.segment(torch.cat((learned, fixed), dim=1), self.output_shape)
