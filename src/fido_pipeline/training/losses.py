"""Multilabel loss emphasizing vessel overlap and connectivity."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


def _soft_erode(image):
    first = -functional.max_pool2d(-image, (3, 1), stride=1, padding=(1, 0))
    second = -functional.max_pool2d(-image, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(first, second)


def _soft_skeleton(image, iterations: int):
    opened = functional.max_pool2d(_soft_erode(image), 3, stride=1, padding=1)
    skeleton = functional.relu(image - opened)
    for _ in range(iterations):
        image = _soft_erode(image)
        opened = functional.max_pool2d(_soft_erode(image), 3, stride=1, padding=1)
        delta = functional.relu(image - opened)
        skeleton = skeleton + functional.relu(delta - skeleton * delta)
    return skeleton


class MultilabelSegmentationLoss(nn.Module):
    def __init__(
        self,
        *,
        class_weights: tuple[float, ...] | list[float],
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        vessel_cldice_weight: float = 0.2,
        vessel_index: int = 0,
        skeleton_iterations: int = 10,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.cldice_weight = float(vessel_cldice_weight)
        self.vessel_index = int(vessel_index)
        self.skeleton_iterations = int(skeleton_iterations)

    def forward(self, logits, target, valid=None):
        if logits.shape != target.shape:
            raise ValueError(f"logits and target differ: {logits.shape} != {target.shape}")
        mask = torch.ones_like(target[:, :1]) if valid is None else valid
        mask = mask.expand_as(target)
        weights = self.class_weights.to(logits)[None, :, None, None]
        bce = functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * mask * weights).sum() / (mask * weights).sum().clamp_min(1)
        probability = torch.sigmoid(logits) * mask
        truth = target * mask
        dimensions = (0, 2, 3)
        intersection = (probability * truth).sum(dim=dimensions)
        denominator = probability.sum(dim=dimensions) + truth.sum(dim=dimensions)
        dice_per_class = (2 * intersection + 1) / (denominator + 1)
        dice_loss = ((1 - dice_per_class) * self.class_weights.to(logits)).sum() / self.class_weights.sum()
        cldice_loss = logits.new_tensor(0.0)
        if self.cldice_weight:
            predicted_vessel = probability[:, self.vessel_index:self.vessel_index + 1]
            true_vessel = truth[:, self.vessel_index:self.vessel_index + 1]
            predicted_skeleton = _soft_skeleton(predicted_vessel, self.skeleton_iterations)
            true_skeleton = _soft_skeleton(true_vessel, self.skeleton_iterations)
            precision = (predicted_skeleton * true_vessel).sum() / predicted_skeleton.sum().clamp_min(1e-6)
            sensitivity = (true_skeleton * predicted_vessel).sum() / true_skeleton.sum().clamp_min(1e-6)
            cldice_loss = 1 - (2 * precision * sensitivity) / (precision + sensitivity).clamp_min(1e-6)
        total = self.bce_weight * bce + self.dice_weight * dice_loss + self.cldice_weight * cldice_loss
        return total, {
            "loss": total.detach(), "bce": bce.detach(), "dice_loss": dice_loss.detach(),
            "cldice_loss": cldice_loss.detach(), "dice_per_class": dice_per_class.detach(),
        }
