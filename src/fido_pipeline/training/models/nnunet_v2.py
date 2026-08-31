"""2D residual-encoder nnU-Net v2 controls for multilabel fundus masks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _normalization(channels: int) -> nn.Module:
    return nn.InstanceNorm2d(channels, eps=1e-5, affine=True)


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, *, stride: int = 1):
        super().__init__()
        self.skip = (
            nn.Conv2d(input_channels, output_channels, 1, stride=stride, bias=True)
            if stride != 1 or input_channels != output_channels else nn.Identity()
        )
        self.convolutions = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=True),
            _normalization(output_channels), nn.LeakyReLU(.01, inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=True),
            _normalization(output_channels),
        )
        self.activation = nn.LeakyReLU(.01, inplace=True)

    def forward(self, value):
        return self.activation(self.convolutions(value) + self.skip(value))


class ResidualStage(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int, blocks: int, *, stride: int):
        super().__init__(
            ResidualBlock(input_channels, output_channels, stride=stride),
            *(ResidualBlock(output_channels, output_channels) for _ in range(blocks - 1)),
        )


class DecoderStage(nn.Module):
    def __init__(self, input_channels: int, skip_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(input_channels, skip_channels, 2, stride=2, bias=True)
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * skip_channels, skip_channels, 3, padding=1, bias=True),
            _normalization(skip_channels), nn.LeakyReLU(.01, inplace=True),
        )

    def forward(self, value, skip):
        return self.fusion(torch.cat((self.up(value), skip), dim=1))


class NNUNetDecoder(nn.Module):
    def __init__(self, channels: tuple[int, ...], classes: int):
        super().__init__()
        self.stages = nn.ModuleList([
            DecoderStage(channels[index], channels[index - 1])
            for index in range(len(channels) - 1, 0, -1)
        ])
        decoded_channels = tuple(reversed(channels[:-1]))
        self.head = nn.Conv2d(channels[0], classes, 1, bias=True)
        self.auxiliary_heads = nn.ModuleList([
            nn.Conv2d(channel, classes, 1, bias=True)
            for channel in decoded_channels[:-1]
        ])

    def forward_features(self, skips):
        values, value = [], skips[-1]
        for stage, skip in zip(self.stages, reversed(skips[:-1]), strict=True):
            value = stage(value, skip)
            values.append(value)
        return values

    def logits(self, values, *, output_shape, training: bool, deep_supervision: bool):
        primary = self.head(values[-1])
        if not training or not deep_supervision:
            return primary
        auxiliaries = [
            F.interpolate(head(value), size=output_shape, mode="bilinear", align_corners=False)
            for head, value in
            zip(self.auxiliary_heads, values[:-1], strict=True)
        ]
        return (primary, *reversed(auxiliaries))


class FundusNNUNetV2(nn.Module):
    """ResidualEncoderUNet topology used by the modern nnU-Net v2 presets."""

    channels = (32, 64, 128, 256, 320, 320)
    blocks = (1, 3, 4, 6, 6, 6)

    def __init__(self, classes: int, *, pretrained: bool = False, deep_supervision=True):
        super().__init__()
        del pretrained
        self.deep_supervision = bool(deep_supervision)
        self.features = nn.ModuleList()
        previous = 3
        for index, (channels, blocks) in enumerate(zip(self.channels, self.blocks, strict=True)):
            self.features.append(ResidualStage(previous, channels, blocks, stride=1 if index == 0 else 2))
            previous = channels
        self.decoder = NNUNetDecoder(self.channels, classes)

    def encode(self, image):
        skips, value = [], image
        for stage in self.features:
            value = stage(value); skips.append(value)
        return skips

    def forward(self, image):
        values = self.decoder.forward_features(self.encode(image))
        return self.decoder.logits(
            values, output_shape=image.shape[-2:], training=self.training,
            deep_supervision=self.deep_supervision,
        )


class FundusNNUNetV2VesselRest(FundusNNUNetV2):
    """Shared residual encoder with independent vessel and remaining-class decoders."""

    def __init__(self, classes: int, *, pretrained: bool = False, deep_supervision=True):
        if classes < 2:
            raise ValueError("vessel/rest model requires at least two classes")
        super().__init__(classes, pretrained=pretrained, deep_supervision=deep_supervision)
        self.decoder = nn.Identity()
        self.vessel_decoder = NNUNetDecoder(self.channels, 1)
        self.rest_decoder = NNUNetDecoder(self.channels, classes - 1)

    @staticmethod
    def _join(vessel, rest):
        if isinstance(vessel, tuple):
            return tuple(torch.cat((v, r), dim=1) for v, r in zip(vessel, rest, strict=True))
        return torch.cat((vessel, rest), dim=1)

    def forward(self, image):
        skips = self.encode(image)
        vessel_values = self.vessel_decoder.forward_features(skips)
        rest_values = self.rest_decoder.forward_features(skips)
        vessel = self.vessel_decoder.logits(vessel_values, output_shape=image.shape[-2:], training=self.training, deep_supervision=self.deep_supervision)
        rest = self.rest_decoder.logits(rest_values, output_shape=image.shape[-2:], training=self.training, deep_supervision=self.deep_supervision)
        return self._join(vessel, rest)


class FundusNNUNetV2ClassRefine(FundusNNUNetV2):
    """Shared nnU-Net with lightweight class-specific full-resolution corrections."""

    def __init__(self, classes: int, *, pretrained: bool = False, deep_supervision=True):
        super().__init__(classes, pretrained=pretrained, deep_supervision=deep_supervision)
        self.refinement_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.channels[0] + 1, 24, 3, padding=1, bias=True),
                _normalization(24), nn.LeakyReLU(.01, inplace=True),
                nn.Conv2d(24, 1, 3, padding=1, bias=True),
            ) for _ in range(classes)
        ])

    def forward(self, image):
        values = self.decoder.forward_features(self.encode(image))
        coarse = self.decoder.head(values[-1])
        refined = torch.cat([
            coarse[:, index:index + 1] + head(torch.cat((values[-1], coarse[:, index:index + 1]), dim=1))
            for index, head in enumerate(self.refinement_heads)
        ], dim=1)
        if not self.training or not self.deep_supervision:
            return refined
        auxiliaries = [
            F.interpolate(head(value), size=image.shape[-2:], mode="bilinear", align_corners=False)
            for head, value in
            zip(self.decoder.auxiliary_heads, values[:-1], strict=True)
        ]
        return (refined, *reversed(auxiliaries))
