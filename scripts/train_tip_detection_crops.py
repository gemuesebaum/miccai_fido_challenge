#!/usr/bin/env python3
"""Train the CF tip/junction heatmap DETECTOR on tip-anchored crops.

The existing full-1024x1024 CF keypoint model (``tool_keypoints_0X__cf``)
already works well, so this isn't fixing a broken model the way the OCT
mask-input redesign is (see ``train_mask_tip_keypoints.py``). The point
here is effective resolution and generalization: training and evaluating
on the *entire* 1024x1024 frame means a genuinely thin instrument tip is
still only a handful of raw pixels once ConvNeXt has downsampled it, and
the detector never sees the tip anchored at different positions/framings
the way ``TipCropDataset`` already lets the (separate) crop-*refinement*
model see it. This applies that same crop-based idea to the detector
itself: train on jittered, tip-anchored 512x512 or 256x256 crops (four
categories -- see ``TipDetectionCropDataset``'s docstring: tip / shaft /
endoilluminator / background) with a genuinely higher effective
resolution and full geometric+photometric augmentation.

Consequence: at inference time there is no known tip to anchor a crop on
(that's the entire point of a *detector*), so applying this model to a
full frame requires real sliding-window inference -- tile the frame,
run each crop, stitch heatmaps back into full-frame coordinates via
elementwise max, then peak-find. That is NOT implemented by this script
(training only); it is separate, not-yet-written inference code.

Architecture: ``TipJunctionHeatmapConvNeXtUNet`` -- the exact same class
the full-frame CF model already uses, with ``pretrained=True`` (a CF crop
*is* a real photometric image, so ImageNet features are worth keeping,
unlike the OCT mask-input models where ``pretrained=False``). One combined
model per crop size (tip crops already carry the junction in-frame most of
the time at these crop sizes, so there is no separate tips-only CF variant
the way there is for OCT).

Data: ``TipDetectionCropDataset``/``TipDetectionCropEvaluationDataset``
(``fido_pipeline.training.tip_detection_crops``) built directly from
``tool_keypoints_v1`` + ``semantic_masks_v1`` -- no photometric-image
precompute step needed (unlike OCT's predicted-mask cache), since these
crops read the real microscope image directly, live, per draw.

Elastic augmentation is disabled for the same reason ``train_tool_keypoints.py``
disables it: it would warp the image without an equal-and-opposite warp on
the (currently exact) point-derived heatmap target. Everything else --
flip, affine rotation/translation/scale, full photometric -- stays on, with
a more liberal translation range than the project default (see
``--maximum-translation-fraction``).

Usage:
    python scripts/train_tip_detection_crops.py --crop-size 256 --output outputs/training/tip_detection_crops_01__cf_256
    python scripts/train_tip_detection_crops.py --crop-size 512 --output outputs/training/tip_detection_crops_01__cf_512
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fido_pipeline.training import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    HeatmapPresenceLoss, TipDetectionCropDataset, TipDetectionCropEvaluationDataset,
    fraction_train_validation_split, load_tool_keypoint_records,
)
from fido_pipeline.training.models import TipJunctionHeatmapConvNeXtUNet

DEFAULT_BATCH_SIZE = {256: 32, 512: 16}
CHANNEL_WEIGHTS = (1.0, 2.0)  # (tip, junction) -- same as every other tip/junction model in this project


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crop-size", type=int, required=True, choices=(256, 512))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--semantic-mask-cache", type=Path, default=Path("data/processed/semantic_masks_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-scenario", default="Scenario_10")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=6.0)
    parser.add_argument("--jitter-px", type=float, default=90.0)
    parser.add_argument(
        "--exclusion-radius-px", type=float, default=0.0,
        help="Shaft crops: minimum exact rectangle-to-point distance from every tip/junction. "
        "0 (default) means exactly 'does not contain the point' -- a tip cut off right at the "
        "boundary is a deliberately included, harder negative, not an edge case to avoid.",
    )
    parser.add_argument("--sample-ratio", type=int, nargs=4, default=(3, 1, 1, 1), metavar=("TIP", "SHAFT", "ENDO", "BG"))
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-4)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument("--presence-weight", type=float, default=1.0)
    parser.add_argument("--heatmap-weight", type=float, default=1.0)
    parser.add_argument(
        "--maximum-translation-fraction", type=float, default=0.175,
        help="Geometric augmentation translation range, as a fraction of the crop dimension. "
        "More liberal than SHARED_GEOMETRY's 0.05 default.",
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backbone", default="tiny", choices=("tiny", "small"))
    parser.add_argument(
        "--pretrained", type=int, default=1,
        help="ImageNet-pretrained ConvNeXt stem. On by default -- this IS a real photometric image.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_case_ids(case_ids: list[str], *, test_scenario: str, validation_fraction: float, seed: int):
    test_ids = [case_id for case_id in case_ids if case_id.startswith(f"{test_scenario}_")]
    development_ids = [case_id for case_id in case_ids if case_id not in set(test_ids)]
    if not development_ids:
        raise ValueError(f"no cases left for train/validation after excluding {test_scenario!r}")
    local_train, local_validation = fraction_train_validation_split(
        development_ids, validation_fraction=validation_fraction, seed=seed,
    )
    train_ids = [development_ids[i] for i in local_train]
    validation_ids = [development_ids[i] for i in local_validation]
    return train_ids, validation_ids, test_ids


def build_augmentation(crop_size: int, maximum_translation_fraction: float):
    """Full geometric + photometric -- this is a real photometric image,
    unlike the OCT mask-input models. Elastic stays off (see module
    docstring: would decorrelate the image from the point-derived heatmap)."""
    configuration = replace(
        FundusAugmentationConfiguration(output_shape=(crop_size, crop_size), elastic_probability=0.0),
        maximum_translation_fraction=maximum_translation_fraction,
    )
    return FundusSegmentationAugmentation(configuration)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for shadow_parameter, parameter in zip(self.shadow.parameters(), model.parameters()):
            shadow_parameter.mul_(self.decay).add_(parameter.detach(), alpha=1 - self.decay)
        for shadow_buffer, buffer in zip(self.shadow.buffers(), model.buffers()):
            shadow_buffer.copy_(buffer)


def make_scheduler(optimizer, *, warmup_epochs: int, total_epochs: int):
    def schedule(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def run_epoch(
    model, loss_fn, loader, device, *, augmentation=None, optimizer=None,
    gradient_clip_norm: float | None = None, ema: EMA | None = None,
):
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        image = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        presence = batch["presence"].to(device, non_blocking=True)
        awing_weight = batch["awing_weight"].to(device, non_blocking=True)

        if training and augmentation is not None:
            combined_target = torch.cat([target, awing_weight], dim=1)
            image, combined_target, valid = augmentation(image, combined_target, valid)
            target, awing_weight = combined_target[:, :2], combined_target[:, 2:]

        with torch.set_grad_enabled(training):
            output = model(image)
            loss, metrics = loss_fn(output, target, valid, presence, awing_weight)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if gradient_clip_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

        batch_size = image.shape[0]
        count += batch_size
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value) * batch_size
    return {name: total / max(count, 1) for name, total in totals.items()}


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    batch_size = args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZE[args.crop_size]

    args.output.mkdir(parents=True, exist_ok=True)
    records = load_tool_keypoint_records(args.keypoints)
    all_case_ids = sorted(
        case_id for case_id, record in records.items()
        if any("cf" in sides for sides in record["tools"].values())
    )
    print(f"{len(all_case_ids)} cases have a cf keypoint label")

    train_ids, validation_ids, test_ids = split_case_ids(
        all_case_ids, test_scenario=args.test_scenario,
        validation_fraction=args.validation_fraction, seed=args.seed,
    )
    print(f"train={len(train_ids)} validation={len(validation_ids)} test={len(test_ids)}")

    train_dataset = TipDetectionCropDataset(
        args.raw, records, train_ids, args.semantic_mask_cache,
        crop_size=args.crop_size, sigma=args.sigma, samples_per_epoch=args.samples_per_epoch,
        jitter_px=args.jitter_px, exclusion_radius_px=args.exclusion_radius_px,
        ratio=tuple(args.sample_ratio), seed=args.seed,
    )
    validation_dataset = TipDetectionCropEvaluationDataset(
        args.raw, records, validation_ids, args.semantic_mask_cache,
        crop_size=args.crop_size, sigma=args.sigma, exclusion_radius_px=args.exclusion_radius_px,
    )
    test_dataset = TipDetectionCropEvaluationDataset(
        args.raw, records, test_ids, args.semantic_mask_cache,
        crop_size=args.crop_size, sigma=args.sigma, exclusion_radius_px=args.exclusion_radius_px,
    ) if test_ids else None
    print(f"train samples/epoch={len(train_dataset)} validation crops={len(validation_dataset)} "
          f"test crops={0 if test_dataset is None else len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.workers, drop_last=len(train_dataset) > batch_size,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=args.workers,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=args.workers,
    ) if test_dataset is not None else None

    model = TipJunctionHeatmapConvNeXtUNet(pretrained=bool(args.pretrained), backbone=args.backbone).to(device)
    loss_fn = HeatmapPresenceLoss(
        presence_weight=args.presence_weight, heatmap_weight=args.heatmap_weight,
        channel_weights=CHANNEL_WEIGHTS,
    )
    augmentation = build_augmentation(args.crop_size, args.maximum_translation_fraction).to(device)

    encoder_parameters = list(model.features.parameters())
    encoder_ids = {id(p) for p in encoder_parameters}
    head_parameters = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.encoder_learning_rate},
            {"params": head_parameters, "lr": args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = make_scheduler(optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs)
    ema = EMA(model, args.ema_decay) if args.use_ema else None

    history = []
    best_validation_loss = float("inf")
    best_epoch = -1
    best_validation_loss_raw = float("inf")
    best_epoch_raw = -1
    epochs_without_improvement = 0
    started = time.time()

    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, loss_fn, train_loader, device, augmentation=augmentation,
            optimizer=optimizer, gradient_clip_norm=args.gradient_clip_norm, ema=ema,
        )
        scheduler.step()
        evaluation_model = ema.shadow if ema is not None else model
        validation_metrics = run_epoch(evaluation_model, loss_fn, validation_loader, device)
        # See train_mask_tip_keypoints.py's identical comment: this extra pass
        # only tracks the RAW model's independent best-so-far for `best_raw.pt`
        # -- early stopping/checkpoint selection stays governed by the EMA
        # (or raw, if --use-ema 0) model's validation loss, unchanged.
        raw_validation_metrics = (
            run_epoch(model, loss_fn, validation_loader, device) if ema is not None else validation_metrics
        )

        row = {
            "epoch": epoch, "train": train_metrics, "validation": validation_metrics,
            "validation_raw": raw_validation_metrics if ema is not None else None,
            "learning_rate": scheduler.get_last_lr(), "elapsed_s": time.time() - started,
        }
        history.append(row)

        improved = validation_metrics["loss"] < best_validation_loss
        if improved:
            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(evaluation_model.state_dict(), args.output / "best.pt")
        else:
            epochs_without_improvement += 1
        status = "BEST" if improved else f"stale {epochs_without_improvement}/{args.early_stopping_patience}"
        print(
            f"[{epoch + 1}/{args.epochs}] train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_presence_acc={validation_metrics['presence_accuracy']:.3f} [{status}]"
        )
        if ema is not None and raw_validation_metrics["loss"] < best_validation_loss_raw:
            best_validation_loss_raw = raw_validation_metrics["loss"]
            best_epoch_raw = epoch
            torch.save(model.state_dict(), args.output / "best_raw.pt")
        if not improved and epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch + 1})")
            break

    torch.save(evaluation_model.state_dict(), args.output / "final_ema.pt" if ema is not None else args.output / "final.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2))

    if test_loader is not None:
        best_state = torch.load(args.output / "best.pt", map_location=device)
        model.load_state_dict(best_state)
        test_metrics = run_epoch(model, loss_fn, test_loader, device)
        (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2))
        print("test:", test_metrics)

    run_metadata = {
        "modality": "cf", "crop_size": args.crop_size, "sigma": args.sigma, "batch_size": batch_size,
        "jitter_px": args.jitter_px, "exclusion_radius_px": args.exclusion_radius_px,
        "sample_ratio": list(args.sample_ratio), "heatmap_loss": "adaptive_wing",
        "maximum_translation_fraction": args.maximum_translation_fraction,
        "semantic_mask_cache": str(args.semantic_mask_cache),
        "architecture": "TipJunctionHeatmapConvNeXtUNet",
        "test_scenario": args.test_scenario, "validation_fraction": args.validation_fraction,
        "seed": args.seed, "backbone": args.backbone, "pretrained": bool(args.pretrained),
        "epochs_run": len(history), "best_epoch": best_epoch, "best_validation_loss": best_validation_loss,
        "train_cases": len(train_ids), "validation_cases": len(validation_ids), "test_cases": len(test_ids),
        "validation_crops": len(validation_dataset), "test_crops": 0 if test_dataset is None else len(test_dataset),
    }
    (args.output / "run.json").write_text(json.dumps(run_metadata, indent=2))
    print(f"Done. Best epoch {best_epoch + 1}, validation loss {best_validation_loss:.4f}")


if __name__ == "__main__":
    main()
