"""ConvNeXt-Tiny encoder with a conventional multiscale U-Net decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


class DecoderBlock(nn.Module):
    def __init__(self, input_channels: int, skip_channels: int, output_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels + skip_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.GELU(),
        )

    def forward(self, value, skip):
        value = functional.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((value, skip), dim=1))


def _group_count(channels: int) -> int:
    return next(group for group in range(min(32, channels), 0, -1) if channels % group == 0)


class ConvNeXtUNet(nn.Module):
    """ImageNet-pretrained ConvNeXt-Tiny and explicit four-scale decoder."""

    def __init__(
        self, classes: int, *, pretrained: bool = True,
        normalize_input: bool = True, deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = convnext_tiny(weights=weights)
        self.features = backbone.features
        self.normalize_input = bool(normalize_input)
        self.deep_supervision = bool(deep_supervision)
        self.register_buffer("image_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None])
        self.register_buffer("image_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None])
        self.decoder3 = DecoderBlock(768, 384, 384)
        self.decoder2 = DecoderBlock(384, 192, 192)
        self.decoder1 = DecoderBlock(192, 96, 96)
        self.auxiliary_head_16 = nn.Conv2d(384, classes, 1)
        self.auxiliary_head_8 = nn.Conv2d(192, classes, 1)
        self.head = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1, bias=False),
            nn.GroupNorm(32, 64), nn.GELU(), nn.Conv2d(64, classes, 1),
        )

    def forward(self, image):
        output_shape = image.shape[-2:]
        if self.normalize_input:
            image = (image - self.image_mean) / self.image_std
        value = image
        skips = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in (1, 3, 5, 7):
                skips.append(value)
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        primary = functional.interpolate(
            self.head(scale_4), size=output_shape, mode="bilinear", align_corners=False,
        )
        if not self.training or not self.deep_supervision:
            return primary
        auxiliary_8 = functional.interpolate(
            self.auxiliary_head_8(scale_8), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        auxiliary_16 = functional.interpolate(
            self.auxiliary_head_16(scale_16), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        return primary, auxiliary_8, auxiliary_16


class FundusConvNeXtUNet(ConvNeXtUNet):
    pass


class FundusHighResolutionConvNeXtUNet(ConvNeXtUNet):
    """ConvNeXt context plus genuine 1/2- and full-resolution RGB skips."""

    def __init__(self, classes: int, *, pretrained: bool = True, deep_supervision=True):
        super().__init__(classes, pretrained=pretrained, deep_supervision=deep_supervision)
        self.high_resolution_full = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.GELU(),
        )
        self.high_resolution_half = nn.Sequential(
            nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.GroupNorm(16, 48), nn.GELU(),
        )
        self.refine_half = DecoderBlock(96, 48, 48)
        self.refine_full = DecoderBlock(48, 24, 32)
        self.auxiliary_head_4 = nn.Conv2d(96, classes, 1)
        self.auxiliary_head_2 = nn.Conv2d(48, classes, 1)
        self.head = nn.Conv2d(32, classes, 1)

    def _primary_logits(self, features):
        return self.head(features)

    def forward(self, image):
        output_shape = image.shape[-2:]
        full_skip = self.high_resolution_full(image)
        half_skip = self.high_resolution_half(full_skip)
        encoder_input = (
            (image - self.image_mean) / self.image_std
            if self.normalize_input else image
        )
        value, skips = encoder_input, []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in (1, 3, 5, 7):
                skips.append(value)
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        scale_2 = self.refine_half(scale_4, half_skip)
        scale_1 = self.refine_full(scale_2, full_skip)
        primary = self._primary_logits(scale_1)
        if not self.training or not self.deep_supervision:
            return primary
        auxiliary_2 = functional.interpolate(
            self.auxiliary_head_2(scale_2), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        auxiliary_4 = functional.interpolate(
            self.auxiliary_head_4(scale_4), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        auxiliary_8 = functional.interpolate(
            self.auxiliary_head_8(scale_8), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        auxiliary_16 = functional.interpolate(
            self.auxiliary_head_16(scale_16), size=output_shape,
            mode="bilinear", align_corners=False,
        )
        return primary, auxiliary_2, auxiliary_4, auxiliary_8, auxiliary_16


class OCTEnfaceConvNeXtUNet(ConvNeXtUNet):
    """Three deterministic OCT projections consumed directly as image channels."""

    pass
