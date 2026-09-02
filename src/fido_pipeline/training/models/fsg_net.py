"""Adapters for the pinned official FSG-Net implementation.

The vendored network returns probabilities.  Our trainer requires logits, so
this adapter removes only the three terminal sigmoid layers.  Architecture and
guided-refinement operations otherwise remain those of the upstream model.
"""

from __future__ import annotations

from torch import nn

from .vendor.fsgnet_upstream import FSGNet as _OfficialFSGNet


class FSGNet(nn.Module):
    """Official FSG-Net topology with multilabel logits and deep supervision."""

    upstream_repository = "https://github.com/ZombaSY/FSG-Net-pytorch"
    upstream_commit = "9d18c1a5b4a895bd86c958dbd00b0da035d0f8aa"

    def __init__(
        self, classes: int, *, pretrained: bool = False, deep_supervision: bool = True,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        # FSG-Net has no ImageNet-pretrained encoder.  Accepting this argument
        # keeps it compatible with the common model factory.
        self.pretrained_requested = bool(pretrained)
        self.deep_supervision = bool(deep_supervision)
        self.network = _OfficialFSGNet(
            channel=3, n_classes=classes, base_c=base_channels,
            depths=(3, 3, 9, 3), kernel_size=3,
        )
        self.network.output_layer1 = self.network.output_layer1[0]
        self.network.output_layer2 = self.network.output_layer2[0]
        self.network.output_layer3 = self.network.output_layer3[0]

    def forward(self, image):
        primary, auxiliary_2, auxiliary_4 = self.network(image)
        if not self.training or not self.deep_supervision:
            return primary
        return primary, auxiliary_2, auxiliary_4
