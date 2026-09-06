"""ConvNeXt-Tiny encoder with a conventional multiscale U-Net decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


class _SoftStem(nn.Module):
    """Two stride-2 convs replacing ConvNeXt's single 4x4/stride-4 patchify.

    The plain patchify stem never produces a genuine stride-2 feature, so a
    high-resolution decoder branch fusing with it has to fall back to raw
    RGB. This exposes the real intermediate stride-2 activation instead,
    normalized the same way torchvision's own stem normalizes its output.
    """

    def __init__(self, out_channels: int = 96, mid_channels: int = 48) -> None:
        super().__init__()
        from torchvision.models.convnext import LayerNorm2d

        self.to_stride2 = nn.Sequential(
            nn.Conv2d(3, mid_channels, 3, stride=2, padding=1, bias=False),
            LayerNorm2d(mid_channels), nn.GELU(),
        )
        self.to_stride4 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, 3, stride=2, padding=1, bias=False),
            LayerNorm2d(out_channels),
        )

    def forward(self, image):
        stride2 = self.to_stride2(image)
        stride4 = self.to_stride4(stride2)
        return stride4, stride2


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
        backbone: str = "tiny", global_context: bool = False,
    ) -> None:
        super().__init__()
        from torchvision.models import (
            ConvNeXt_Small_Weights, ConvNeXt_Tiny_Weights, convnext_small, convnext_tiny,
        )

        # Small shares Tiny's channel widths (96/192/384/768) -- only stage 3
        # goes from 9 to 27 blocks -- so the decoder below is unaffected by
        # this choice; it exists to test whether more depth/receptive field
        # at that stage, not more resolution, is the actual bottleneck.
        constructors = {
            "tiny": (convnext_tiny, ConvNeXt_Tiny_Weights),
            "small": (convnext_small, ConvNeXt_Small_Weights),
        }
        if backbone not in constructors:
            raise ValueError(f"backbone must be one of {tuple(constructors)}")
        self.backbone_name = backbone
        constructor, weights_enum = constructors[backbone]
        weights = weights_enum.DEFAULT if pretrained else None
        network = constructor(weights=weights)
        self.features = network.features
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
        # A shared whole-image summary broadcast back into the deepest
        # feature map, so every spatial location's decision carries a
        # literal global signal regardless of how concentrated ConvNeXt's
        # effective (as opposed to nominal) receptive field actually is.
        self.global_context_pool = nn.AdaptiveAvgPool2d(1) if global_context else None
        self.global_context_project = (
            nn.Sequential(nn.Linear(768, 768), nn.GELU(), nn.Linear(768, 768))
            if global_context else None
        )

    def _apply_global_context(self, deepest_feature):
        if self.global_context_pool is None:
            return deepest_feature
        context = self.global_context_pool(deepest_feature).flatten(1)
        context = self.global_context_project(context)
        return deepest_feature + context[:, :, None, None]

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
        skips[3] = self._apply_global_context(skips[3])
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

    def __init__(
        self, classes: int, *, pretrained: bool = True, deep_supervision=True,
        backbone: str = "tiny", global_context: bool = False, stem: str = "patchify",
    ):
        super().__init__(
            classes, pretrained=pretrained, deep_supervision=deep_supervision,
            backbone=backbone, global_context=global_context,
        )
        self.high_resolution_full = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False), nn.GroupNorm(8, 24), nn.GELU(),
        )
        self.high_resolution_half = nn.Sequential(
            nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.GroupNorm(16, 48), nn.GELU(),
        )
        if stem not in ("patchify", "soft"):
            raise ValueError("stem must be 'patchify' or 'soft'")
        self.stem_mode = stem
        # 'soft' replaces the encoder's 4x4/stride-4 patchify with two
        # stride-2 convs (see _SoftStem), fusing the genuine intermediate
        # semantic stride-2 activation into half_skip -- which otherwise
        # only ever sees raw RGB reprocessed from scratch, with no identity
        # information at all.
        self.soft_stem = _SoftStem(out_channels=96, mid_channels=48) if stem == "soft" else None
        self.stem_projection = nn.Conv2d(48, 48, 1) if stem == "soft" else None
        self.refine_half = DecoderBlock(96, 48, 48)
        self.refine_full = DecoderBlock(48, 24, 32)
        self.auxiliary_head_4 = nn.Conv2d(96, classes, 1)
        self.auxiliary_head_2 = nn.Conv2d(48, classes, 1)
        self.head = nn.Conv2d(32, classes, 1)

    def _primary_logits(self, features):
        return self.head(features)

    def _encode(self, image):
        full_skip = self.high_resolution_full(image)
        half_skip = self.high_resolution_half(full_skip)
        encoder_input = (
            (image - self.image_mean) / self.image_std
            if self.normalize_input else image
        )
        skips = []
        if self.soft_stem is not None:
            value, stem_stride2 = self.soft_stem(encoder_input)
            half_skip = half_skip + self.stem_projection(stem_stride2)
            remaining_layers = enumerate(self.features[1:], start=1)
        else:
            value = encoder_input
            remaining_layers = enumerate(self.features)
        for index, layer in remaining_layers:
            value = layer(value)
            if index in (1, 3, 5, 7):
                skips.append(value)
        skips[3] = self._apply_global_context(skips[3])
        return skips, full_skip, half_skip

    def forward(self, image):
        output_shape = image.shape[-2:]
        skips, full_skip, half_skip = self._encode(image)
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


class _ToolUnionRefinementHead(nn.Module):
    """Canonical class logits with an explicit shared instrument-union branch."""

    def __init__(self, input_channels: int, classes: int, tool_indices: tuple[int, ...]):
        super().__init__()
        self.class_head = nn.Conv2d(input_channels, classes, 1)
        self.union_head = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, padding=1, bias=False),
            nn.GroupNorm(8, 16), nn.GELU(), nn.Conv2d(16, 1, 1),
        )
        self.tool_indices = frozenset(map(int, tool_indices))

    def forward(self, features):
        classes = self.class_head(features)
        union = self.union_head(features)
        # The shared union logit controls geometry; class-specific residuals
        # decide identity. Output channels remain checkpoint/deployment compatible.
        return torch.cat(tuple(
            classes[:, index:index + 1] + union
            if index in self.tool_indices else classes[:, index:index + 1]
            for index in range(classes.shape[1])
        ), dim=1)


class FundusHighResolutionToolUnionConvNeXtUNet(FundusHighResolutionConvNeXtUNet):
    """High-resolution model that decouples shared tool extent from identity."""

    def __init__(
        self, classes: int, *, tool_indices: tuple[int, ...] | None = None, pretrained: bool = True,
        deep_supervision: bool = True, backbone: str = "tiny", global_context: bool = False,
        stem: str = "patchify",
    ) -> None:
        super().__init__(
            classes, pretrained=pretrained, deep_supervision=deep_supervision,
            backbone=backbone, global_context=global_context, stem=stem,
        )
        tool_indices = tuple(range(1, classes)) if tool_indices is None else tool_indices
        if not tool_indices:
            raise ValueError("tool-union model requires at least one tool output")
        self.head = _ToolUnionRefinementHead(32, classes, tool_indices)


class FundusHighResolutionToolExtentConvNeXtUNet(FundusHighResolutionConvNeXtUNet):
    """Independent tool extent, identity and boundary supervision.

    Inference still returns the canonical class logits expected everywhere in
    deployment.  Training additionally returns explicit auxiliary logits so
    complete shape and object identity no longer have to compete in one head.
    """

    def __init__(
        self, classes: int, *, tool_indices: tuple[int, ...], pretrained: bool = True,
        deep_supervision: bool = True, backbone: str = "tiny", global_context: bool = False,
        stem: str = "patchify",
    ) -> None:
        super().__init__(
            classes, pretrained=pretrained, deep_supervision=deep_supervision,
            backbone=backbone, global_context=global_context, stem=stem,
        )
        if not tool_indices:
            raise ValueError("tool-extent model requires tool indices")
        self.tool_indices = tuple(map(int, tool_indices))
        self.class_head = nn.Conv2d(32, classes, 1)
        self.extent_head = nn.Sequential(
            nn.Conv2d(32, 24, 3, padding=1, bias=False),
            nn.GroupNorm(8, 24), nn.GELU(), nn.Conv2d(24, 1, 1),
        )
        self.boundary_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.GroupNorm(8, 16), nn.GELU(), nn.Conv2d(16, 1, 1),
        )
        self.head = nn.Identity()

    def _primary_logits(self, features):
        class_logits = self.class_head(features)
        extent = self.extent_head(features).to(dtype=class_logits.dtype)
        identity = class_logits[:, self.tool_indices]
        conditioned = (
            extent + functional.log_softmax(identity, dim=1)
        ).to(dtype=class_logits.dtype)
        # Do not use indexed in-place assignment here. MONAI MetaTensor under
        # CUDA autocast can promote the right-hand side to float32 while the
        # destination remains float16, which makes index_put reject the batch.
        tool_position = {
            class_index: local_index
            for local_index, class_index in enumerate(self.tool_indices)
        }
        output = torch.cat(tuple(
            conditioned[:, tool_position[index]:tool_position[index] + 1]
            if index in tool_position else class_logits[:, index:index + 1]
            for index in range(class_logits.shape[1])
        ), dim=1)
        if self.training:
            return output, extent, identity, self.boundary_head(features)
        return output

    def forward(self, image):
        # Reproduce the parent feature path but retain final features for the
        # independent heads and return a structured training payload.
        output_shape = image.shape[-2:]
        skips, full_skip, half_skip = self._encode(image)
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        scale_2 = self.refine_half(scale_4, half_skip)
        scale_1 = self.refine_full(scale_2, full_skip)
        result = self._primary_logits(scale_1)
        if not self.training:
            return result
        primary, extent, identity, boundary = result
        auxiliaries = tuple(functional.interpolate(
            head(feature), size=output_shape, mode="bilinear", align_corners=False,
        ) for head, feature in (
            (self.auxiliary_head_2, scale_2), (self.auxiliary_head_4, scale_4),
            (self.auxiliary_head_8, scale_8), (self.auxiliary_head_16, scale_16),
        ))
        return {
            "logits": primary, "deep_supervision": auxiliaries,
            "tool_extent_logits": extent, "tool_identity_logits": identity,
            "tool_boundary_logits": boundary,
        }


class OCTEnfaceConvNeXtUNet(ConvNeXtUNet):
    """Three deterministic OCT projections consumed directly as image channels."""

    pass


class TipJunctionHeatmapConvNeXtUNet(FundusHighResolutionConvNeXtUNet):
    """Full-resolution (tip, junction) heatmaps plus a per-channel presence logit.

    Channel 0 is the class-agnostic tip heatmap (0-2 instances get baked into
    one target via an elementwise max, see the loss module), channel 1 is
    the junction heatmap (forceps only; ~0 target elsewhere). The presence
    head reads the same global-context bottleneck feature the segmentation
    models already pool for their own context branch -- "is this keypoint
    even in the frame" is a whole-image question, unlike "where is it",
    which is why it gets its own head instead of being read off the
    heatmap's peak value.
    """

    HEATMAP_CHANNELS = 2  # tip, junction

    def __init__(
        self, *, pretrained: bool = True, deep_supervision: bool = True,
        backbone: str = "tiny", stem: str = "patchify",
    ) -> None:
        super().__init__(
            self.HEATMAP_CHANNELS, pretrained=pretrained, deep_supervision=deep_supervision,
            backbone=backbone, global_context=True, stem=stem,
        )
        bottleneck_channels = 768  # tiny/small share this width; see class docstring above
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(bottleneck_channels, 64), nn.GELU(), nn.Linear(64, self.HEATMAP_CHANNELS),
        )

    def forward(self, image):
        output_shape = image.shape[-2:]
        skips, full_skip, half_skip = self._encode(image)
        presence_logits = self.presence_head(skips[3])
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        scale_2 = self.refine_half(scale_4, half_skip)
        scale_1 = self.refine_full(scale_2, full_skip)
        heatmaps = self._primary_logits(scale_1)
        if not self.training or not self.deep_supervision:
            return heatmaps, presence_logits
        auxiliary_2 = functional.interpolate(
            self.auxiliary_head_2(scale_2), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_4 = functional.interpolate(
            self.auxiliary_head_4(scale_4), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_8 = functional.interpolate(
            self.auxiliary_head_8(scale_8), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_16 = functional.interpolate(
            self.auxiliary_head_16(scale_16), size=output_shape, mode="bilinear", align_corners=False,
        )
        return (heatmaps, auxiliary_2, auxiliary_4, auxiliary_8, auxiliary_16), presence_logits


class TipOnlyHeatmapConvNeXtUNet(TipJunctionHeatmapConvNeXtUNet):
    """``TipJunctionHeatmapConvNeXtUNet`` with a single (tip) heatmap channel.

    Used for the tips-only ablation: identical architecture otherwise, so
    ``HEATMAP_CHANNELS`` alone (read polymorphically by the parent's
    ``__init__``, both for the heatmap head and for sizing the presence
    head) is what changes.
    """

    HEATMAP_CHANNELS = 1


class TipJunctionSegmentationConvNeXtUNet(TipJunctionHeatmapConvNeXtUNet):
    """TipJunctionHeatmapConvNeXtUNet plus an auxiliary tool-segmentation head.

    Junction detection is fundamentally a shape question -- "where does
    this object's width change from thin to thick" -- that a segmentation
    head must already answer correctly (getting the object's boundary/width
    right at every point) to segment the tool well, independent of whether
    the raw en-face OCT projection makes that transition visually obvious
    on its own. Supervising the shared encoder/decoder with real per-pixel
    tool masks (semantic_masks_v1, already in the same raw-scan/native
    convention as this model's own input for both modalities) is meant to
    give the network that shape representation directly, as a scaffold, if
    it isn't otherwise picking it up from the heatmap/presence losses alone.

    The segmentation head reads the same full-resolution decoder features
    as the heatmap head (``scale_1``) and is purely an auxiliary training
    signal -- it changes nothing about the deployed keypoint contract other
    than returning one extra tuple element, which callers that don't care
    about it can simply ignore.
    """

    SEGMENTATION_CLASSES = 2  # forceps, cannula -- matches extract_tool_keypoints.TOOL_CLASSES

    def __init__(
        self, *, pretrained: bool = True, deep_supervision: bool = True,
        backbone: str = "tiny", stem: str = "patchify",
    ) -> None:
        super().__init__(
            pretrained=pretrained, deep_supervision=deep_supervision, backbone=backbone, stem=stem,
        )
        self.segmentation_head = nn.Conv2d(32, self.SEGMENTATION_CLASSES, 1)
        self.segmentation_auxiliary_2 = nn.Conv2d(48, self.SEGMENTATION_CLASSES, 1)
        self.segmentation_auxiliary_4 = nn.Conv2d(96, self.SEGMENTATION_CLASSES, 1)
        self.segmentation_auxiliary_8 = nn.Conv2d(192, self.SEGMENTATION_CLASSES, 1)
        self.segmentation_auxiliary_16 = nn.Conv2d(384, self.SEGMENTATION_CLASSES, 1)

    def forward(self, image):
        output_shape = image.shape[-2:]
        skips, full_skip, half_skip = self._encode(image)
        presence_logits = self.presence_head(skips[3])
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        scale_2 = self.refine_half(scale_4, half_skip)
        scale_1 = self.refine_full(scale_2, full_skip)
        heatmaps = self._primary_logits(scale_1)
        segmentation = self.segmentation_head(scale_1)
        if not self.training or not self.deep_supervision:
            return heatmaps, presence_logits, segmentation
        auxiliary_2 = functional.interpolate(
            self.auxiliary_head_2(scale_2), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_4 = functional.interpolate(
            self.auxiliary_head_4(scale_4), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_8 = functional.interpolate(
            self.auxiliary_head_8(scale_8), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_16 = functional.interpolate(
            self.auxiliary_head_16(scale_16), size=output_shape, mode="bilinear", align_corners=False,
        )
        segmentation_auxiliary_2 = functional.interpolate(
            self.segmentation_auxiliary_2(scale_2), size=output_shape, mode="bilinear", align_corners=False,
        )
        segmentation_auxiliary_4 = functional.interpolate(
            self.segmentation_auxiliary_4(scale_4), size=output_shape, mode="bilinear", align_corners=False,
        )
        segmentation_auxiliary_8 = functional.interpolate(
            self.segmentation_auxiliary_8(scale_8), size=output_shape, mode="bilinear", align_corners=False,
        )
        segmentation_auxiliary_16 = functional.interpolate(
            self.segmentation_auxiliary_16(scale_16), size=output_shape, mode="bilinear", align_corners=False,
        )
        return (
            (heatmaps, auxiliary_2, auxiliary_4, auxiliary_8, auxiliary_16),
            presence_logits,
            (segmentation, segmentation_auxiliary_2, segmentation_auxiliary_4,
             segmentation_auxiliary_8, segmentation_auxiliary_16),
        )


class TipCropRefinementConvNeXtUNet(FundusHighResolutionConvNeXtUNet):
    """Binary tool-vs-background mask + presence, for a small tip-anchored
    crop rather than a full frame.

    Unlike ``TipJunctionSegmentationConvNeXtUNet`` (mask is an auxiliary
    scaffold for heatmap regression there), the mask IS the primary output
    here -- there is no heatmap head at all. Tool identity is already
    resolved by the upstream full-frame model before a crop is ever taken,
    so this only ever predicts foreground-tool-vs-background within the
    crop (1 output channel). The presence head answers "is a tip genuinely
    in this crop" (as opposed to an empty or off-target crop from a wrong
    upstream anchor) -- same whole-crop-question rationale as
    ``TipJunctionHeatmapConvNeXtUNet``'s own presence head, reusing the
    same bottleneck feature.

    ``stem="patchify"`` (default) keeps the pretrained ConvNeXt stem fully
    intact and relies only on the already-present additive
    ``high_resolution_full``/``high_resolution_half`` raw-image branches
    for detail; ``stem="soft"`` additionally replaces the pretrained
    patchify layer with two stride-2 convs, feeding a genuine intermediate
    activation into ``half_skip`` on top of that (see
    ``FundusHighResolutionConvNeXtUNet`` and ``_SoftStem`` above). Both are
    real, independently useful configurations of this one class -- compare
    them empirically rather than picking one on theory.
    """

    MASK_CLASSES = 1

    def __init__(
        self, *, pretrained: bool = True, deep_supervision: bool = True,
        backbone: str = "tiny", stem: str = "patchify",
    ) -> None:
        super().__init__(
            self.MASK_CLASSES, pretrained=pretrained, deep_supervision=deep_supervision,
            backbone=backbone, global_context=True, stem=stem,
        )
        bottleneck_channels = 768  # tiny/small share this width; see class docstring above
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(bottleneck_channels, 64), nn.GELU(), nn.Linear(64, 1),
        )

    def forward(self, image):
        output_shape = image.shape[-2:]
        skips, full_skip, half_skip = self._encode(image)
        presence_logits = self.presence_head(skips[3])
        scale_16 = self.decoder3(skips[3], skips[2])
        scale_8 = self.decoder2(scale_16, skips[1])
        scale_4 = self.decoder1(scale_8, skips[0])
        scale_2 = self.refine_half(scale_4, half_skip)
        scale_1 = self.refine_full(scale_2, full_skip)
        mask_logits = self._primary_logits(scale_1)
        if not self.training or not self.deep_supervision:
            return mask_logits, presence_logits
        auxiliary_2 = functional.interpolate(
            self.auxiliary_head_2(scale_2), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_4 = functional.interpolate(
            self.auxiliary_head_4(scale_4), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_8 = functional.interpolate(
            self.auxiliary_head_8(scale_8), size=output_shape, mode="bilinear", align_corners=False,
        )
        auxiliary_16 = functional.interpolate(
            self.auxiliary_head_16(scale_16), size=output_shape, mode="bilinear", align_corners=False,
        )
        return (mask_logits, auxiliary_2, auxiliary_4, auxiliary_8, auxiliary_16), presence_logits
