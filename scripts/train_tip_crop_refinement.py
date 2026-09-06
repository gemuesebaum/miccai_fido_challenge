#!/usr/bin/env python3
"""Train the tip-anchored crop-refinement model (TipCropRefinementConvNeXtUNet).

Given a small crop centered near a tool tip (as an upstream keypoint model
would provide, imperfectly), predicts a binary tool-vs-background mask at
much higher effective resolution than the full-frame segmentation model
sees, plus a presence logit ("is a tip genuinely in this crop") used to
gate whether the refined mask should ever be spliced into the full-frame
prediction.

Data: the same tool_keypoints_v1 ground truth ToolKeypointDataset consumes
(``scripts/extract_tool_keypoints.py``'s cache) plus semantic_masks_v1 for
the binary tool mask. See TipCropDataset/TipCropEvaluationDataset
(src/fido_pipeline/training/tip_crop_dataset.py) for the 3:1:1
tip/shaft/empty sampling regime and the deterministic once-per-tip
validation/test crops.

Elastic deformation is never applied here (no --elastic-probability flag
at all) -- it would warp the crop's exact thin-structure geometry, which is
the entire point of this model, the same reasoning train_tool_keypoints.py
already applies to point labels. Every other augmentation (flip, affine
rotation/translation/scale, full photometric) stays on via
FundusAugmentationConfiguration with elastic_probability=0.

Usage:
    python scripts/train_tip_crop_refinement.py --crop-size 192 --stem soft \\
        --output outputs/training/tip_crop_refinement_01__cf_192_soft
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fido_pipeline.training import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    TipCropDataset, TipCropEvaluationDataset, TipCropRefinementLoss,
    fraction_train_validation_split, load_tool_keypoint_records,
)
from fido_pipeline.training.models import TipCropRefinementConvNeXtUNet

DEFAULT_BATCH_SIZE = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", choices=("cf", "oct"), default="cf")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--semantic-mask-cache", type=Path, default=Path("data/processed/semantic_masks_v1"))
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-scenario", default="Scenario_10")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)

    parser.add_argument("--crop-size", type=int, default=192, help="128, 192, or 256")
    parser.add_argument("--stem", choices=("patchify", "soft"), default="patchify")
    parser.add_argument("--backbone", default="tiny", choices=("tiny", "small"))
    parser.add_argument("--pretrained", type=int, default=1)

    parser.add_argument(
        "--jitter-px", type=float, default=90.0,
        help="Tip-crop center translation jitter, +/- px -- should meet/exceed the runtime "
        "gate's own distance tolerance so training sees worse anchor error than inference will.",
    )
    parser.add_argument(
        "--exclusion-radius-px", type=float, default=128.0,
        help="Shaft crops: minimum exact rectangle-to-tip-point distance (not a center-distance "
        "proxy -- see rectangle_distance_to_point) the crop window must maintain from every tip "
        "in the case.",
    )
    parser.add_argument(
        "--sample-ratio", type=int, nargs=3, default=(3, 1, 1), metavar=("TIP", "SHAFT", "EMPTY"),
        help="Training draw ratio, tip:shaft:empty.",
    )
    parser.add_argument("--samples-per-epoch", type=int, default=None)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-4)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument("--mask-bce-weight", type=float, default=1.0)
    parser.add_argument("--mask-dice-weight", type=float, default=1.0)
    parser.add_argument("--presence-weight", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_case_ids(case_ids: list[str], *, test_scenario: str, validation_fraction: float, seed: int):
    test_indices = [i for i, case_id in enumerate(case_ids) if case_id.startswith(f"{test_scenario}_")]
    development_indices = [i for i in range(len(case_ids)) if i not in set(test_indices)]
    development_case_ids = [case_ids[i] for i in development_indices]
    if not development_case_ids:
        raise ValueError(f"no cases left for train/validation after excluding {test_scenario!r}")
    local_train, local_validation = fraction_train_validation_split(
        development_case_ids, validation_fraction=validation_fraction, seed=seed,
    )
    train_indices = [development_indices[i] for i in local_train]
    validation_indices = [development_indices[i] for i in local_validation]
    return train_indices, validation_indices, test_indices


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
        mask = batch["mask"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        presence = batch["presence"].to(device, non_blocking=True)

        if training and augmentation is not None:
            # Same warp applied to image/mask/valid jointly -- see
            # train_tool_keypoints.py's identical pattern. No elastic term
            # is ever configured into this augmentation (see module
            # docstring), so this stays flip/affine/photometric only.
            image, mask, valid = augmentation(image, mask, valid)

        with torch.set_grad_enabled(training):
            output = model(image)
            loss, metrics = loss_fn(output, mask, presence, valid)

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
    args.output.mkdir(parents=True, exist_ok=True)

    records = load_tool_keypoint_records(args.keypoints)
    all_case_ids = sorted(records)
    train_indices, validation_indices, test_indices = split_case_ids(
        all_case_ids, test_scenario=args.test_scenario,
        validation_fraction=args.validation_fraction, seed=args.seed,
    )
    train_case_ids = [all_case_ids[i] for i in train_indices]
    validation_case_ids = [all_case_ids[i] for i in validation_indices]
    test_case_ids = [all_case_ids[i] for i in test_indices]

    dataset_kwargs = dict(
        raw_root=args.raw, records=records, semantic_mask_cache=args.semantic_mask_cache,
        modality=args.modality, crop_size=args.crop_size, projection_cache=args.projection_cache,
    )
    train_dataset = TipCropDataset(
        case_ids=train_case_ids, samples_per_epoch=args.samples_per_epoch,
        jitter_px=args.jitter_px, exclusion_radius_px=args.exclusion_radius_px,
        ratio=tuple(args.sample_ratio), seed=args.seed, **dataset_kwargs,
    )
    validation_dataset = TipCropEvaluationDataset(
        case_ids=validation_case_ids, jitter_px=args.jitter_px,
        exclusion_radius_px=args.exclusion_radius_px, seed=args.seed + 1000, **dataset_kwargs,
    )
    test_dataset = TipCropEvaluationDataset(
        case_ids=test_case_ids, jitter_px=args.jitter_px,
        exclusion_radius_px=args.exclusion_radius_px, seed=args.seed + 2000, **dataset_kwargs,
    )
    print(
        f"train draws/epoch={len(train_dataset)} (from {len(train_dataset._source.case_ids)} cases), "
        f"validation crops={len(validation_dataset)}, test crops={len(test_dataset)}", flush=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, num_workers=args.workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.workers)

    model = TipCropRefinementConvNeXtUNet(
        pretrained=bool(args.pretrained), backbone=args.backbone, stem=args.stem,
    ).to(device)
    loss_fn = TipCropRefinementLoss(
        mask_bce_weight=args.mask_bce_weight, mask_dice_weight=args.mask_dice_weight,
        presence_weight=args.presence_weight,
    )
    # elastic_probability=0 always -- see module docstring. output_shape
    # matches the crop, not any full-frame convention.
    augmentation = FundusSegmentationAugmentation(
        FundusAugmentationConfiguration(
            output_shape=(args.crop_size, args.crop_size), elastic_probability=0.0,
        ),
    ).to(device)

    encoder_parameters, head_parameters = [], []
    for name, parameter in model.named_parameters():
        (encoder_parameters if name.startswith("features.") else head_parameters).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": args.encoder_learning_rate},
        {"params": head_parameters, "lr": args.head_learning_rate},
    ], weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs)
    ema = EMA(model, args.ema_decay) if args.use_ema else None

    run_metadata = {
        "architecture": "TipCropRefinementConvNeXtUNet", "modality": args.modality,
        "crop_size": args.crop_size, "stem": args.stem, "backbone": args.backbone,
        "jitter_px": args.jitter_px, "exclusion_radius_px": args.exclusion_radius_px,
        "sample_ratio": list(args.sample_ratio), "epochs": args.epochs,
        "train_cases": len(train_dataset._source.case_ids),
        "validation_cases": len(validation_case_ids), "test_cases": len(test_case_ids),
    }
    (args.output / "run.json").write_text(json.dumps(run_metadata, indent=2) + "\n")

    best_validation_loss = float("inf")
    stale_epochs = 0
    started = time.time()
    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, loss_fn, train_loader, device, augmentation=augmentation,
            optimizer=optimizer, gradient_clip_norm=args.gradient_clip_norm, ema=ema,
        )
        scheduler.step()
        evaluation_model = ema.shadow if ema is not None else model
        validation_metrics = run_epoch(evaluation_model, loss_fn, validation_loader, device)

        validation_loss = validation_metrics["loss"]
        is_best = validation_loss < best_validation_loss
        if is_best:
            best_validation_loss = validation_loss
            stale_epochs = 0
            torch.save(
                {"model": evaluation_model.state_dict(), "epoch": epoch, "configuration": run_metadata},
                args.output / "best.pt",
            )
        else:
            stale_epochs += 1

        elapsed_minutes = (time.time() - started) / 60
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | train loss {train_metrics['loss']:.4f} "
            f"presence {train_metrics['presence_loss']:.4f} | val loss {validation_loss:.4f} "
            f"presence {validation_metrics['presence_loss']:.4f} "
            f"{'BEST' if is_best else f'stale {stale_epochs}/{args.early_stopping_patience}'} | "
            f"{elapsed_minutes:.1f} min total", flush=True,
        )
        if stale_epochs >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch + 1}", flush=True)
            break

    torch.save(
        {"model": (ema.shadow if ema is not None else model).state_dict(), "configuration": run_metadata},
        args.output / "final_ema.pt" if ema is not None else args.output / "final.pt",
    )

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = run_epoch(model, loss_fn, test_loader, device)
    test_metrics["best_epoch"] = checkpoint["epoch"]
    (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2) + "\n")
    print(f"Test complete using best epoch {checkpoint['epoch']} | {test_metrics}", flush=True)


if __name__ == "__main__":
    main()
