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


def _boundary_strength(mask):
    dilated = functional.max_pool2d(mask, 3, stride=1, padding=1)
    eroded = -functional.max_pool2d(-mask, 3, stride=1, padding=1)
    return (dilated - eroded).clamp(0, 1)


def _tip_weight_map(mask: torch.Tensor) -> torch.Tensor:
    """Per-pixel weight over one binary object mask (H, W) emphasizing its tip.

    A cheap proxy for "the instrument tip" that needs no skeletonization: the
    object pixel nearest to any image border is presumed to be where the
    tool enters the frame (the uninformative handle end, since the handle
    looks the same across every tool class); the weight then grows with
    distance from that anchor, peaking at 1 at the farthest point -- the
    other extremal end of the object, which for a held instrument is its tip.
    Returns zeros where the mask is empty.
    """
    if not bool(mask.any()):
        return torch.zeros_like(mask, dtype=torch.float32)
    height, width = mask.shape[-2:]
    ys, xs = torch.nonzero(mask, as_tuple=True)
    border_distance = torch.minimum(
        torch.minimum(ys.float(), (height - 1 - ys).float()),
        torch.minimum(xs.float(), (width - 1 - xs).float()),
    )
    anchor = torch.argmin(border_distance)
    anchor_y, anchor_x = ys[anchor].float(), xs[anchor].float()
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=mask.device, dtype=torch.float32),
        torch.arange(width, device=mask.device, dtype=torch.float32),
        indexing="ij",
    )
    distance = torch.sqrt((grid_y - anchor_y) ** 2 + (grid_x - anchor_x) ** 2)
    weight = distance * mask.float()
    peak = weight.amax().clamp_min(1e-6)
    return weight / peak


class MultilabelSegmentationLoss(nn.Module):
    def __init__(
        self,
        *,
        class_weights: tuple[float, ...] | list[float],
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        vessel_cldice_weight: float = 0.1,
        vessel_boundary_weight: float = 0.0,
        vessel_index: int = 0,
        skeleton_iterations: int = 10,
        topk_fraction: float = 0.15,
        topk_bce_mix: float = 0.0,
        tool_indices: tuple[int, ...] = (),
        tool_identity_weight: float = 0.25,
        tool_object_identity_weight: float = 0.0,
        tool_union_dice_weight: float = 0.25,
        tool_union_bce_weight: float = 0.0,
        tool_separation_weight: float = 0.1,
        tool_separation_radius: int = 2,
        deep_supervision_weights: tuple[float, ...] = (1.0, 0.25, 0.0),
        auxiliary_cldice: bool = False,
        structured_tool_extent_weight: float = 0.0,
        structured_tool_boundary_weight: float = 0.0,
        structured_tool_identity_weight: float = 0.0,
        structured_tool_identity_dice_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.cldice_weight = float(vessel_cldice_weight)
        self.boundary_weight = float(vessel_boundary_weight)
        self.vessel_index = int(vessel_index)
        self.skeleton_iterations = int(skeleton_iterations)
        if not 0 < topk_fraction <= 1:
            raise ValueError("topk_fraction must be in (0, 1]")
        if not 0 <= topk_bce_mix <= 1:
            raise ValueError("topk_bce_mix must be in [0, 1]")
        if not deep_supervision_weights or min(deep_supervision_weights) < 0:
            raise ValueError("deep supervision weights must be non-negative")
        self.topk_fraction = float(topk_fraction)
        self.topk_bce_mix = float(topk_bce_mix)
        self.tool_indices = tuple(map(int, tool_indices))
        self.tool_identity_weight = float(tool_identity_weight)
        self.tool_object_identity_weight = float(tool_object_identity_weight)
        self.tool_union_dice_weight = float(tool_union_dice_weight)
        self.tool_union_bce_weight = float(tool_union_bce_weight)
        self.tool_separation_weight = float(tool_separation_weight)
        self.tool_separation_radius = int(tool_separation_radius)
        if len(set(self.tool_indices)) != len(self.tool_indices):
            raise ValueError("tool indices must be unique")
        if self.tool_separation_radius < 0:
            raise ValueError("tool separation radius cannot be negative")
        self.deep_supervision_weights = tuple(map(float, deep_supervision_weights))
        self.auxiliary_cldice = bool(auxiliary_cldice)
        self.structured_tool_extent_weight = float(structured_tool_extent_weight)
        self.structured_tool_boundary_weight = float(structured_tool_boundary_weight)
        self.structured_tool_identity_weight = float(structured_tool_identity_weight)
        self.structured_tool_identity_dice_weight = float(structured_tool_identity_dice_weight)

    def forward(self, logits, target, valid=None):
        if isinstance(logits, dict):
            return self._structured(logits, target, valid)
        if isinstance(logits, (tuple, list)):
            if len(logits) > len(self.deep_supervision_weights):
                raise ValueError("not enough deep-supervision weights for model outputs")
            outputs = []
            for index, (output, weight) in enumerate(zip(
                logits, self.deep_supervision_weights, strict=False,
            )):
                if weight > 0:
                    outputs.append((
                        float(weight),
                        self._single(
                            output, target, valid,
                            include_cldice=index == 0 or self.auxiliary_cldice,
                        ),
                    ))
            if not outputs:
                raise ValueError("at least one deep-supervision output needs positive weight")
            total = sum(weight * item[0] for weight, item in outputs)
            metrics = dict(outputs[0][1][1])
            metrics["loss"] = total.detach()
            metrics["deep_supervision_loss"] = total.detach()
            metrics["primary_loss"] = outputs[0][1][0].detach()
            return total, metrics
        return self._single(logits, target, valid)

    def _structured(self, outputs, target, valid):
        primary = outputs["logits"]
        supervised = (primary, *tuple(outputs.get("deep_supervision", ())))
        base_loss, metrics = self.forward(supervised, target, valid)
        indices = torch.as_tensor(self.tool_indices, device=target.device)
        tool_truth = target.index_select(1, indices)
        union_truth = tool_truth.amax(dim=1, keepdim=True)
        union_valid = (
            torch.ones_like(union_truth) if valid is None else valid[:, :1]
        )
        extent_logits = outputs["tool_extent_logits"]
        extent_bce = functional.binary_cross_entropy_with_logits(
            extent_logits, union_truth, reduction="none",
        )
        extent_bce = (extent_bce * union_valid).sum() / union_valid.sum().clamp_min(1)
        extent_probability = torch.sigmoid(extent_logits) * union_valid
        intersection = (extent_probability * union_truth).sum()
        denominator = extent_probability.sum() + union_truth.sum()
        extent_dice = 1 - (2 * intersection + 1) / (denominator + 1)
        extent_loss = extent_bce + extent_dice

        true_boundary = _boundary_strength(union_truth)
        boundary_logits = outputs["tool_boundary_logits"]
        boundary_bce_pixels = functional.binary_cross_entropy_with_logits(
            boundary_logits, true_boundary, reduction="none",
        )[union_valid > 0]
        if boundary_bce_pixels.numel():
            boundary_count = max(1, int(round(self.topk_fraction * boundary_bce_pixels.numel())))
            boundary_bce = torch.topk(
                boundary_bce_pixels, boundary_count, sorted=False,
            ).values.mean()
        else:
            boundary_bce = primary.new_tensor(0.)
        boundary_probability = torch.sigmoid(boundary_logits) * union_valid
        boundary_intersection = (boundary_probability * true_boundary).sum()
        boundary_denominator = boundary_probability.sum() + true_boundary.sum()
        boundary_dice = 1 - (2 * boundary_intersection + 1) / (boundary_denominator + 1)
        boundary_loss = boundary_bce + boundary_dice

        identity_logits = outputs["tool_identity_logits"]
        identity_target = tool_truth.argmax(dim=1)
        foreground = union_truth[:, 0] > .5
        identity_loss = (
            functional.cross_entropy(identity_logits, identity_target, reduction="none")[foreground].mean()
            if foreground.any() else primary.new_tensor(0.)
        )
        # Categorical CE alone under-weights small/thin tool classes on a
        # per-pixel basis. A softmax multi-class Dice term adds a
        # complementary region-overlap gradient, restricted to the same
        # foreground pixels CE is supervised on.
        identity_dice_loss = primary.new_tensor(0.)
        if self.structured_tool_identity_dice_weight and foreground.any():
            identity_probability = torch.softmax(identity_logits, dim=1)
            foreground_mask = foreground.unsqueeze(1).float()
            masked_probability = identity_probability * foreground_mask
            masked_truth = tool_truth * foreground_mask
            dimensions = (0, 2, 3)
            intersection = (masked_probability * masked_truth).sum(dim=dimensions)
            denominator = masked_probability.sum(dim=dimensions) + masked_truth.sum(dim=dimensions)
            identity_dice_per_class = (2 * intersection + 1) / (denominator + 1)
            identity_dice_loss = (1 - identity_dice_per_class).mean()
        total = (
            base_loss
            + self.structured_tool_extent_weight * extent_loss
            + self.structured_tool_boundary_weight * boundary_loss
            + self.structured_tool_identity_weight * identity_loss
            + self.structured_tool_identity_dice_weight * identity_dice_loss
        )
        metrics.update({
            "loss": total.detach(),
            "structured_tool_extent_loss": extent_loss.detach(),
            "structured_tool_boundary_loss": boundary_loss.detach(),
            "structured_tool_identity_loss": identity_loss.detach(),
            "structured_tool_identity_dice_loss": identity_dice_loss.detach(),
        })
        return total, metrics

    def _single(self, logits, target, valid=None, *, include_cldice=True):
        if logits.shape != target.shape:
            raise ValueError(f"logits and target differ: {logits.shape} != {target.shape}")
        mask = torch.ones_like(target[:, :1]) if valid is None else valid
        mask = mask.expand_as(target)
        weights = self.class_weights.to(logits)[None, :, None, None]
        pixel_bce = functional.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        class_topk_losses = []
        class_full_losses = []
        for class_index in range(logits.shape[1]):
            values = pixel_bce[:, class_index][mask[:, class_index] > 0]
            if values.numel() == 0:
                class_topk_losses.append(logits.new_tensor(0.0))
                class_full_losses.append(logits.new_tensor(0.0))
                continue
            count = max(1, int(round(self.topk_fraction * values.numel())))
            class_topk_losses.append(
                torch.topk(values, count, sorted=False).values.mean()
            )
            class_full_losses.append(values.mean())
        class_topk_losses = torch.stack(class_topk_losses)
        class_full_losses = torch.stack(class_full_losses)
        class_weights = self.class_weights.to(logits)
        topk_bce = (
            class_topk_losses * class_weights
        ).sum() / class_weights.sum().clamp_min(1)
        full_bce = (
            class_full_losses * class_weights
        ).sum() / class_weights.sum().clamp_min(1)
        bce = (
            (1 - self.topk_bce_mix) * full_bce
            + self.topk_bce_mix * topk_bce
        )
        probability = torch.sigmoid(logits) * mask
        truth = target * mask
        dimensions = (0, 2, 3)
        intersection = (probability * truth).sum(dim=dimensions)
        denominator = probability.sum(dim=dimensions) + truth.sum(dim=dimensions)
        dice_per_class = (2 * intersection + 1) / (denominator + 1)
        dice_loss = ((1 - dice_per_class) * self.class_weights.to(logits)).sum() / self.class_weights.sum()
        cldice_loss = logits.new_tensor(0.0)
        if self.cldice_weight and include_cldice:
            predicted_vessel = probability[:, self.vessel_index:self.vessel_index + 1]
            true_vessel = truth[:, self.vessel_index:self.vessel_index + 1]
            predicted_skeleton = _soft_skeleton(predicted_vessel, self.skeleton_iterations)
            true_skeleton = _soft_skeleton(true_vessel, self.skeleton_iterations)
            precision = (predicted_skeleton * true_vessel).sum() / predicted_skeleton.sum().clamp_min(1e-6)
            sensitivity = (true_skeleton * predicted_vessel).sum() / true_skeleton.sum().clamp_min(1e-6)
            cldice_loss = 1 - (2 * precision * sensitivity) / (precision + sensitivity).clamp_min(1e-6)
        boundary_loss = logits.new_tensor(0.0)
        if self.boundary_weight and include_cldice:
            predicted_vessel = probability[:, self.vessel_index:self.vessel_index + 1]
            true_vessel = truth[:, self.vessel_index:self.vessel_index + 1]
            predicted_boundary = _boundary_strength(predicted_vessel)
            true_boundary = _boundary_strength(true_vessel)
            boundary_intersection = (predicted_boundary * true_boundary).sum()
            boundary_denominator = predicted_boundary.sum() + true_boundary.sum()
            boundary_loss = 1 - (2 * boundary_intersection + 1) / (boundary_denominator + 1)
        tool_identity_loss = logits.new_tensor(0.0)
        tool_union_dice_loss = logits.new_tensor(0.0)
        tool_union_bce_loss = logits.new_tensor(0.0)
        tool_object_identity_loss = logits.new_tensor(0.0)
        tool_separation_loss = logits.new_tensor(0.0)
        if self.tool_indices:
            indices = torch.as_tensor(self.tool_indices, device=logits.device)
            tool_logits = logits.index_select(1, indices)
            tool_truth = truth.index_select(1, indices)
            tool_probability = probability.index_select(1, indices)
            tool_foreground = tool_truth.amax(dim=1)

            # On labelled tool pixels, force one identity to win instead of allowing
            # several independent sigmoid heads to explain the same object.
            identity_target = tool_truth.argmax(dim=1)
            identity_ce = functional.cross_entropy(tool_logits, identity_target, reduction="none")
            foreground_valid = tool_foreground > 0.5
            if foreground_valid.any():
                tool_identity_loss = identity_ce[foreground_valid].mean()

            # Pool identity evidence over each labelled tool object/class. This
            # explicitly discourages a single instrument from changing identity
            # along its shaft when highlights interrupt its local appearance.
            object_losses = []
            for batch_index in range(logits.shape[0]):
                for identity in range(tool_truth.shape[1]):
                    object_pixels = tool_truth[batch_index, identity] > .5
                    if object_pixels.any():
                        pooled_logits = tool_logits[batch_index, :, object_pixels].mean(dim=1)
                        object_losses.append(functional.cross_entropy(
                            pooled_logits[None],
                            torch.tensor([identity], device=logits.device),
                        ))
            if object_losses:
                tool_object_identity_loss = torch.stack(object_losses).mean()

            predicted_union = 1 - torch.prod(1 - tool_probability.clamp(0, 1), dim=1)
            union_intersection = (predicted_union * tool_foreground).sum()
            union_denominator = predicted_union.sum() + tool_foreground.sum()
            tool_union_dice_loss = 1 - (2 * union_intersection + 1) / (union_denominator + 1)
            union_valid = mask[:, 0]
            # BCE on sigmoid probabilities is deliberately rejected by AMP.
            # Convert the probabilistic OR to a stable float32 logit and use
            # the autocast-safe logits formulation instead.
            union_probability_fp32 = predicted_union.float().clamp(1e-6, 1 - 1e-6)
            union_logits = torch.logit(union_probability_fp32)
            union_bce_pixels = functional.binary_cross_entropy_with_logits(
                union_logits, tool_foreground.float(), reduction="none",
            )[union_valid > 0]
            if union_bce_pixels.numel():
                count = max(1, int(round(self.topk_fraction * union_bce_pixels.numel())))
                tool_union_bce_loss = torch.topk(
                    union_bce_pixels, count, sorted=False,
                ).values.mean()

            # Penalize different tool identities not only when they overlap, but
            # also when they touch within the configured object-separation radius.
            radius = self.tool_separation_radius
            kernel = 2 * radius + 1
            pair_losses = []
            for first in range(tool_probability.shape[1]):
                for second in range(first + 1, tool_probability.shape[1]):
                    neighbour = functional.max_pool2d(
                        tool_probability[:, second:second + 1], kernel,
                        stride=1, padding=radius,
                    )
                    pair_losses.append((tool_probability[:, first:first + 1] * neighbour).mean())
                    reverse = functional.max_pool2d(
                        tool_probability[:, first:first + 1], kernel,
                        stride=1, padding=radius,
                    )
                    pair_losses.append((tool_probability[:, second:second + 1] * reverse).mean())
            if pair_losses:
                tool_separation_loss = torch.stack(pair_losses).mean()

        total = (
            self.bce_weight * bce + self.dice_weight * dice_loss
            + self.cldice_weight * cldice_loss
            + self.boundary_weight * boundary_loss
            + self.tool_identity_weight * tool_identity_loss
            + self.tool_object_identity_weight * tool_object_identity_loss
            + self.tool_union_dice_weight * tool_union_dice_loss
            + self.tool_union_bce_weight * tool_union_bce_loss
            + self.tool_separation_weight * tool_separation_loss
        )
        return total, {
            "loss": total.detach(), "bce": bce.detach(),
            "full_bce": full_bce.detach(), "topk_bce": topk_bce.detach(),
            "dice_loss": dice_loss.detach(),
            "cldice_loss": cldice_loss.detach(), "boundary_loss": boundary_loss.detach(),
            "dice_per_class": dice_per_class.detach(),
            "tool_identity_loss": tool_identity_loss.detach(),
            "tool_object_identity_loss": tool_object_identity_loss.detach(),
            "tool_union_dice_loss": tool_union_dice_loss.detach(),
            "tool_union_bce_loss": tool_union_bce_loss.detach(),
            "tool_separation_loss": tool_separation_loss.detach(),
        }



class ExclusiveClassSegmentationLoss(nn.Module):
    """Background competes in the same softmax as every foreground class.

    ``MultilabelSegmentationLoss`` (all profiles, including ``tool_extent``)
    only ever penalizes a false-positive tool pixel through an independent
    per-class/per-extent sigmoid BCE -- a small-gradient minority-class signal
    that the identity softmax (restricted to already-foreground pixels) never
    reinforces. This loss instead runs one categorical softmax over
    background + every foreground class, so predicting a tool where the
    truth is background costs exactly what predicting background over a true
    tool costs, everywhere in the image.

    The background channel is a fixed zero-logit reference rather than a
    learned model output: softmax is shift-invariant, so appending a
    constant-zero channel loses no expressiveness (any real background
    probability is reachable via the other logits alone) while leaving the
    model's output channel count -- and therefore every downstream consumer
    keyed on ``class_names`` -- unchanged.
    """

    def __init__(
        self,
        *,
        class_weights: tuple[float, ...] | list[float],
        background_weight: float = 1.0,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        deep_supervision_weights: tuple[float, ...] = (1.0, 0.25, 0.0),
        tool_indices: tuple[int, ...] = (),
        tool_object_tip_weight: float = 0.0,
        tip_focus_strength: float = 3.0,
        tool_cldice_weight: float = 0.0,
        tool_boundary_weight: float = 0.0,
        skeleton_iterations: int = 10,
    ) -> None:
        super().__init__()
        weights = torch.tensor((float(background_weight), *class_weights), dtype=torch.float32)
        self.register_buffer("class_weights", weights)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        if not deep_supervision_weights or min(deep_supervision_weights) < 0:
            raise ValueError("deep supervision weights must be non-negative")
        self.deep_supervision_weights = tuple(map(float, deep_supervision_weights))
        self.tool_indices = tuple(map(int, tool_indices))
        self.tool_object_tip_weight = float(tool_object_tip_weight)
        self.tip_focus_strength = float(tip_focus_strength)
        self.tool_cldice_weight = float(tool_cldice_weight)
        self.tool_boundary_weight = float(tool_boundary_weight)
        self.skeleton_iterations = int(skeleton_iterations)

    def forward(self, logits, target, valid=None):
        if isinstance(logits, dict):
            raise ValueError("ExclusiveClassSegmentationLoss expects a plain tensor model output")
        if isinstance(logits, (tuple, list)):
            if len(logits) > len(self.deep_supervision_weights):
                raise ValueError("not enough deep-supervision weights for model outputs")
            outputs = [
                (float(weight), self._single(output, target, valid))
                for output, weight in zip(logits, self.deep_supervision_weights, strict=False)
                if weight > 0
            ]
            if not outputs:
                raise ValueError("at least one deep-supervision output needs positive weight")
            total = sum(weight * item[0] for weight, item in outputs)
            metrics = dict(outputs[0][1][1])
            metrics["loss"] = total.detach()
            metrics["deep_supervision_loss"] = total.detach()
            metrics["primary_loss"] = outputs[0][1][0].detach()
            return total, metrics
        return self._single(logits, target, valid)

    def _single(self, logits, target, valid=None):
        if logits.shape != target.shape:
            raise ValueError(f"logits and target differ: {logits.shape} != {target.shape}")
        background_logits = torch.zeros_like(logits[:, :1])
        augmented_logits = torch.cat([background_logits, logits], dim=1)
        background_truth = (1 - target.amax(dim=1, keepdim=True)).clamp(0, 1)
        augmented_target = torch.cat([background_truth, target], dim=1)
        target_index = augmented_target.argmax(dim=1)
        # A pixel is only a valid classification example if every class
        # channel agrees it's labelled there -- matches the convention used
        # for the tool_extent union validity mask above.
        pixel_valid = torch.ones_like(target[:, 0]) if valid is None else valid.amin(dim=1)
        weights = self.class_weights.to(logits)
        ce_pixels = functional.cross_entropy(
            augmented_logits, target_index, weight=weights, reduction="none",
        )
        valid_count = pixel_valid.sum().clamp_min(1)
        ce = (ce_pixels * pixel_valid).sum() / valid_count

        probability = torch.softmax(augmented_logits, dim=1)
        mask = pixel_valid.unsqueeze(1)
        masked_probability = probability * mask
        masked_truth = augmented_target * mask
        dimensions = (0, 2, 3)
        intersection = (masked_probability * masked_truth).sum(dim=dimensions)
        denominator = masked_probability.sum(dim=dimensions) + masked_truth.sum(dim=dimensions)
        dice_per_class = (2 * intersection + 1) / (denominator + 1)
        dice_loss = ((1 - dice_per_class) * weights).sum() / weights.sum()

        # A pixel far from wherever its tool object meets the frame border is
        # presumed closer to the instrument's tip -- the handle looks the
        # same across every tool class, so the tip is what actually has to
        # drive the identity decision. This adds *extra* weight there on top
        # of the uniform per-pixel CE above rather than replacing it.
        tip_ce_loss = logits.new_tensor(0.0)
        if self.tool_indices and self.tool_object_tip_weight:
            tip_weight = torch.zeros_like(target[:, 0])
            for batch_index in range(target.shape[0]):
                for class_index in self.tool_indices:
                    class_mask = target[batch_index, class_index] > .5
                    if class_mask.any():
                        tip_weight[batch_index] = torch.maximum(
                            tip_weight[batch_index], _tip_weight_map(class_mask),
                        )
            pixel_weight = (1. + self.tip_focus_strength * tip_weight) * pixel_valid
            tip_ce_loss = (ce_pixels * pixel_weight).sum() / pixel_weight.sum().clamp_min(1e-6)

        # Topology continuity over the tool union -- plain per-pixel CE/Dice
        # under-penalizes small breaks in a thin instrument shaft, which is a
        # plausible direct cause of holes in the predicted mask.
        tool_cldice_loss = logits.new_tensor(0.0)
        tool_boundary_loss = logits.new_tensor(0.0)
        if self.tool_indices and (self.tool_cldice_weight or self.tool_boundary_weight):
            tool_channels = [index + 1 for index in self.tool_indices]
            predicted_tool = masked_probability[:, tool_channels].amax(dim=1, keepdim=True)
            true_tool = masked_truth[:, tool_channels].amax(dim=1, keepdim=True)
            if self.tool_cldice_weight:
                predicted_skeleton = _soft_skeleton(predicted_tool, self.skeleton_iterations)
                true_skeleton = _soft_skeleton(true_tool, self.skeleton_iterations)
                precision = (predicted_skeleton * true_tool).sum() / predicted_skeleton.sum().clamp_min(1e-6)
                sensitivity = (true_skeleton * predicted_tool).sum() / true_skeleton.sum().clamp_min(1e-6)
                tool_cldice_loss = 1 - (2 * precision * sensitivity) / (precision + sensitivity).clamp_min(1e-6)
            if self.tool_boundary_weight:
                predicted_boundary = _boundary_strength(predicted_tool)
                true_boundary = _boundary_strength(true_tool)
                boundary_intersection = (predicted_boundary * true_boundary).sum()
                boundary_denominator = predicted_boundary.sum() + true_boundary.sum()
                tool_boundary_loss = 1 - (2 * boundary_intersection + 1) / (boundary_denominator + 1)

        total = (
            self.ce_weight * ce + self.dice_weight * dice_loss
            + self.tool_object_tip_weight * tip_ce_loss
            + self.tool_cldice_weight * tool_cldice_loss
            + self.tool_boundary_weight * tool_boundary_loss
        )
        return total, {
            "loss": total.detach(),
            "ce": ce.detach(),
            "dice_loss": dice_loss.detach(),
            # Trainer aggregation expects one Dice value per configured
            # foreground class -- the background slot at index 0 is reported
            # separately since it isn't one of ``configuration.class_names``.
            "dice_per_class": dice_per_class[1:].detach(),
            "background_dice": dice_per_class[0].detach(),
            "cldice_loss": tool_cldice_loss.detach(),
            "tool_object_tip_loss": tip_ce_loss.detach(),
            "tool_cldice_loss": tool_cldice_loss.detach(),
            "tool_boundary_loss": tool_boundary_loss.detach(),
        }
