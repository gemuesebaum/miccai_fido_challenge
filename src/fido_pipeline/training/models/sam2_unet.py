"""Multiclass adaptation of the official SAM2-UNet architecture.

The upstream implementation is vendored at ``external/sam2_unet``.  This
adapter keeps its frozen SAM2/Hiera encoder, trainable per-block adapters,
RFB modules and U-shaped decoder, while supporting Hiera-Tiny, arbitrary
class counts and raw logits required by our loss.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


def _load_upstream():
    project_root = Path(__file__).resolve().parents[4]
    upstream = project_root / "external" / "sam2_unet"
    if not upstream.is_dir():
        raise FileNotFoundError(
            f"SAM2-UNet source missing at {upstream}; clone "
            "https://github.com/WZH0120/SAM2-UNet there"
        )
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from SAM2UNet import Adapter, RFB_modified, Up  # type: ignore
    from sam2.build_sam import build_sam2  # type: ignore
    return Adapter, RFB_modified, Up, build_sam2


class FundusSAM2UNet(nn.Module):
    upstream_repository = "https://github.com/WZH0120/SAM2-UNet"
    upstream_commit = "01598e5"

    def __init__(
        self, classes: int, *, pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        Adapter, RFB, Up, build_sam2 = _load_upstream()
        checkpoint = Path(checkpoint_path) if checkpoint_path else None
        if pretrained and (checkpoint is None or not checkpoint.is_file()):
            raise FileNotFoundError(
                "SAM2 Hiera-Tiny checkpoint is required for pretrained training; "
                f"received {checkpoint!s}"
            )
        sam = build_sam2(
            "sam2_hiera_t.yaml",
            str(checkpoint) if pretrained else None,
            device="cpu", mode="train", apply_postprocessing=False,
        )
        self.features = sam.image_encoder.trunk
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        self.features.blocks = nn.Sequential(
            *(Adapter(block) for block in self.features.blocks)
        )

        # Hiera-Tiny emits 1/4, 1/8, 1/16 and 1/32 features.
        self.rfb1 = RFB(96, 64)
        self.rfb2 = RFB(192, 64)
        self.rfb3 = RFB(384, 64)
        self.rfb4 = RFB(768, 64)
        self.up1 = Up(128, 64)
        self.up2 = Up(128, 64)
        self.up3 = Up(128, 64)
        self.head = nn.Conv2d(64, classes, 1)
        self.side1 = nn.Conv2d(64, classes, 1)
        self.side2 = nn.Conv2d(64, classes, 1)

    def forward(self, source: torch.Tensor):
        size = source.shape[-2:]
        x1, x2, x3, x4 = self.features(source)
        x1, x2 = self.rfb1(x1), self.rfb2(x2)
        x3, x4 = self.rfb3(x3), self.rfb4(x4)
        decoded_16 = self.up1(x4, x3)
        decoded_8 = self.up2(decoded_16, x2)
        decoded_4 = self.up3(decoded_8, x1)
        return (
            F.interpolate(self.head(decoded_4), size=size, mode="bilinear", align_corners=False),
            F.interpolate(self.side2(decoded_8), size=size, mode="bilinear", align_corners=False),
            F.interpolate(self.side1(decoded_16), size=size, mode="bilinear", align_corners=False),
        )
