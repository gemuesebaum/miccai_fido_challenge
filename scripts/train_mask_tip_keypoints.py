#!/usr/bin/env python3
"""Train a tip[/junction] heatmap detector from the segmentation MASK, not
the photometric image.

Motivation: the existing image-input OCT keypoint model
(``tool_keypoints_08__oct``) fails badly relative to its CF counterpart on
the *exact same architecture* -- test-set ``segmentation_loss`` (an
auxiliary head reading the same encoder features, supervised by the same
``semantic_masks_v1`` GT masks this script now uses as *input*) is ~19x
worse for OCT than CF (0.512 vs 0.027), and ``heatmap_loss`` ~11x worse
(0.023 vs 0.002), while presence_accuracy is 1.0 for both. That strongly
suggests the bottleneck is the encoder failing to extract reliable tool
shape from the raw, low-resolution (128x512) OCT projection image, not the
keypoint-from-shape task itself being unlearnable -- this whole
investigation's hand-derived skeleton/ray heuristics already show a tip
estimate is recoverable directly from the mask alone. Feeding the mask as
input instead removes that failure point entirely.

Reuses ``TipJunctionHeatmapConvNeXtUNet``/``TipOnlyHeatmapConvNeXtUNet``
(same ConvNeXt-UNet family, unchanged) fed a 3-channel
(forceps, cannula, union) pseudo-image built from ``semantic_masks_v1`` via
``ToolKeypointDataset(input_source='mask')`` -- no architecture surgery,
the union channel exists purely so this drops into the existing 3-channel
stem. One shared, class-agnostic model across both tools (cannula frames
simply carry an empty junction target), matching the current image-input
model's convention exactly so this is a single-variable (input
representation) comparison.

Photometric augmentation (brightness/contrast/gamma/noise/blur/stripe/
speckle) is disabled -- a binary mask isn't a photometric image. Geometric
augmentation (flip/rotation/scale/translation) stays on; elastic stays off,
same reasoning as ``train_tool_keypoints.py`` (would decorrelate the mask
from the point labels).

``--heads tips`` trains a single (tip) heatmap channel
(``TipOnlyHeatmapConvNeXtUNet``); ``--heads tips_junction`` trains the
existing 2-channel (tip, junction) head unchanged
(``TipJunctionHeatmapConvNeXtUNet``) -- run both to see whether junction
supervision helps or hurts tip localization when trained from mask input.

Usage:
    python scripts/train_mask_tip_keypoints.py --heads tips --output outputs/training/mask_tip_keypoints_01__oct_tips
    python scripts/train_mask_tip_keypoints.py --heads tips_junction --output outputs/training/mask_tip_keypoints_01__oct_tips_junction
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
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    HeatmapPresenceLoss, OCTAugmentationConfiguration, OCTSegmentationAugmentation,
    ToolKeypointDataset, fraction_train_validation_split, load_tool_keypoint_records,
)
from fido_pipeline.training.models import TipJunctionHeatmapConvNeXtUNet, TipOnlyHeatmapConvNeXtUNet

DEFAULT_SIGMA = {"cf": 6.0, "oct": 3.0}
DEFAULT_BATCH_SIZE = {"cf": 8, "oct": 16}
DEFAULT_OUTPUT_SHAPE = {"cf": (1024, 1024), "oct": (128, 512)}
MODEL_BY_HEADS = {"tips": TipOnlyHeatmapConvNeXtUNet, "tips_junction": TipJunctionHeatmapConvNeXtUNet}
CHANNEL_WEIGHTS_BY_HEADS = {"tips": (1.0,), "tips_junction": (1.0, 2.0)}
CHANNELS_BY_HEADS = {"tips": 1, "tips_junction": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", choices=("tips", "tips_junction"), required=True)
    parser.add_argument("--modality", choices=("cf", "oct"), default="oct")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--semantic-mask-cache", type=Path, default=Path("data/processed/semantic_masks_v1"))
    parser.add_argument(
        "--predicted-mask-cache", type=Path, default=None,
        help="Ensemble-predicted mask cache (see scripts/precompute_oct_predicted_masks.py), same "
        "SemanticMaskCache format as --semantic-mask-cache. When given, each draw uses this cache "
        "instead of GT with probability --predicted-mask-probability -- trains on the same "
        "(predicted, imperfect) mask distribution the model sees at deployment, not only clean GT.",
    )
    parser.add_argument("--predicted-mask-probability", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-scenario", default="Scenario_10")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=None, help="Gaussian heatmap sigma in px")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-4)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument(
        "--maximum-translation-fraction", type=float, default=0.175,
        help="Geometric augmentation translation range, as a fraction of the crop/image dimension. "
        "More liberal than SHARED_GEOMETRY's 0.05 default.",
    )
    parser.add_argument("--presence-weight", type=float, default=1.0)
    parser.add_argument("--heatmap-weight", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema", type=int, default=1)
    parser.add_argument(
        "--occlusion-probability", type=float, default=0.0,
        help="Per-sample probability of blanking every currently-present tip (and any junction "
        "it covers) with a random square -- manufactures genuine tip-absent training examples. "
        "0.0 (default) is a pure no-op. Applied to the TRAINING split only, never validation/test.",
    )
    parser.add_argument("--occlusion-size-min", type=int, default=128)
    parser.add_argument("--occlusion-size-max", type=int, default=256)
    parser.add_argument(
        "--decoy-dropout-probability", type=float, default=None,
        help="Independent probability of ALSO blanking an unrelated square (never covering a "
        "surviving tip/junction). Defaults to --occlusion-probability -- without this, 'a square "
        "is blanked somewhere' becomes a trivial shortcut for presence=False all by itself. "
        "Pass 0.0 explicitly to disable and reproduce the unguarded (not recommended) behavior.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backbone", default="tiny", choices=("tiny", "small"))
    parser.add_argument(
        "--pretrained", type=int, default=0,
        help="ImageNet-pretrained ConvNeXt stem. Off by default -- a (forceps, cannula, union) "
        "mask isn't a natural image, so pretrained RGB features aren't expected to help.",
    )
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


def build_mask_augmentation(modality: str, output_shape: tuple[int, int], maximum_translation_fraction: float):
    """Geometric-only: the input is a binary mask, not a photometric image."""
    no_photometric = dict(
        brightness_probability=0.0, contrast_probability=0.0, gamma_probability=0.0,
        noise_probability=0.0, blur_probability=0.0, stripe_probability=0.0,
        speckle_probability=0.0, elastic_probability=0.0,
        projection_mode_probabilities=(1.0, 0.0, 0.0, 0.0),  # lock to "all" channels -- no mean/std/max modes here
        maximum_translation_fraction=maximum_translation_fraction,
    )
    if modality == "cf":
        configuration = replace(FundusAugmentationConfiguration(output_shape=output_shape), **no_photometric)
        return FundusSegmentationAugmentation(configuration)
    configuration = replace(OCTAugmentationConfiguration(output_shape=output_shape), **no_photometric)
    return OCTSegmentationAugmentation(configuration)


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
    model, loss_fn, loader, device, *, channels: int, augmentation=None, optimizer=None,
    gradient_clip_norm: float | None = None, ema: EMA | None = None,
):
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        image = batch["input"].to(device, non_blocking=True)
        # channels=1 (tips-only): keep only the tip channel (index 0) of the
        # dataset's always-2-channel (tip, junction) target/presence/weight.
        target = batch["target"][:, :channels].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        presence = batch["presence"][:, :channels].to(device, non_blocking=True)
        awing_weight = batch["awing_weight"][:, :channels].to(device, non_blocking=True)

        if training and augmentation is not None:
            # Same geometric warp for image and target/weight -- see
            # train_tool_keypoints.py's identical comment for why zero-padded
            # regions reading as "no tool" is harmless (valid=0 there too).
            combined_target = torch.cat([target, awing_weight], dim=1)
            image, combined_target, valid = augmentation(image, combined_target, valid)
            target, awing_weight = combined_target[:, :channels], combined_target[:, channels:]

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
    sigma = args.sigma if args.sigma is not None else DEFAULT_SIGMA[args.modality]
    batch_size = args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZE[args.modality]
    output_shape = DEFAULT_OUTPUT_SHAPE[args.modality]
    channels = CHANNELS_BY_HEADS[args.heads]

    args.output.mkdir(parents=True, exist_ok=True)
    records = load_tool_keypoint_records(args.keypoints)
    all_case_ids = sorted(records)
    full_dataset = ToolKeypointDataset(
        args.raw, records, all_case_ids, modality=args.modality, sigma=sigma,
        semantic_mask_cache=args.semantic_mask_cache, input_source="mask",
        predicted_mask_cache=args.predicted_mask_cache,
        predicted_mask_probability=args.predicted_mask_probability,
        occlusion_probability=args.occlusion_probability,
        occlusion_size_min=args.occlusion_size_min, occlusion_size_max=args.occlusion_size_max,
        decoy_dropout_probability=args.decoy_dropout_probability,
    )
    print(f"{len(full_dataset)}/{len(all_case_ids)} cases have a {args.modality} keypoint label")

    train_indices, validation_indices, test_indices = split_case_ids(
        full_dataset.case_ids, test_scenario=args.test_scenario,
        validation_fraction=args.validation_fraction, seed=args.seed,
    )
    print(f"train={len(train_indices)} validation={len(validation_indices)} test={len(test_indices)}")

    # Occlusion must never touch validation/test -- see the identical note
    # in train_tool_keypoints.py. A separate instance with occlusion off
    # (everything else, including predicted_mask_probability, unchanged)
    # sharing the same case_ids/records gives byte-identical indexing.
    eval_dataset = full_dataset if args.occlusion_probability <= 0 else ToolKeypointDataset(
        args.raw, records, all_case_ids, modality=args.modality, sigma=sigma,
        semantic_mask_cache=args.semantic_mask_cache, input_source="mask",
        predicted_mask_cache=args.predicted_mask_cache,
        predicted_mask_probability=args.predicted_mask_probability,
    )
    train_loader = DataLoader(
        Subset(full_dataset, train_indices), batch_size=batch_size, shuffle=True,
        num_workers=args.workers, drop_last=len(train_indices) > batch_size,
    )
    validation_loader = DataLoader(
        Subset(eval_dataset, validation_indices), batch_size=batch_size, shuffle=False, num_workers=args.workers,
    )
    test_loader = DataLoader(
        Subset(eval_dataset, test_indices), batch_size=batch_size, shuffle=False, num_workers=args.workers,
    ) if test_indices else None

    model_cls = MODEL_BY_HEADS[args.heads]
    model = model_cls(pretrained=bool(args.pretrained), backbone=args.backbone).to(device)
    loss_fn = HeatmapPresenceLoss(
        presence_weight=args.presence_weight, heatmap_weight=args.heatmap_weight,
        channel_weights=CHANNEL_WEIGHTS_BY_HEADS[args.heads],
    )
    augmentation = build_mask_augmentation(
        args.modality, output_shape, args.maximum_translation_fraction,
    ).to(device)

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
            model, loss_fn, train_loader, device, channels=channels, augmentation=augmentation,
            optimizer=optimizer, gradient_clip_norm=args.gradient_clip_norm, ema=ema,
        )
        scheduler.step()
        evaluation_model = ema.shadow if ema is not None else model
        validation_metrics = run_epoch(
            evaluation_model, loss_fn, validation_loader, device, channels=channels,
        )
        # Early stopping/checkpoint selection stays governed by the EMA (or raw,
        # if --use-ema 0) model's own validation loss, unchanged -- this extra
        # pass just tracks the RAW model's independent best-so-far in parallel,
        # purely so `best_raw.pt` is an option later, not a second stopping rule.
        raw_validation_metrics = (
            run_epoch(model, loss_fn, validation_loader, device, channels=channels)
            if ema is not None else validation_metrics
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
        test_metrics = run_epoch(model, loss_fn, test_loader, device, channels=channels)
        (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2))
        print("test:", test_metrics)

        if ema is not None:
            raw_best_state = torch.load(args.output / "best_raw.pt", map_location=device)
            model.load_state_dict(raw_best_state)
            test_metrics_raw = run_epoch(model, loss_fn, test_loader, device, channels=channels)
            (args.output / "test_raw.json").write_text(json.dumps(test_metrics_raw, indent=2))
            print("test (raw, non-EMA best):", test_metrics_raw)

    run_metadata = {
        "modality": args.modality, "heads": args.heads, "input_source": "mask", "sigma": sigma,
        "batch_size": batch_size, "heatmap_loss": "adaptive_wing",
        "semantic_mask_cache": str(args.semantic_mask_cache),
        "predicted_mask_cache": str(args.predicted_mask_cache) if args.predicted_mask_cache else None,
        "predicted_mask_probability": args.predicted_mask_probability if args.predicted_mask_cache else None,
        "maximum_translation_fraction": args.maximum_translation_fraction,
        "architecture": model_cls.__name__,
        "output_shape": output_shape, "test_scenario": args.test_scenario,
        "validation_fraction": args.validation_fraction, "seed": args.seed,
        "backbone": args.backbone, "pretrained": bool(args.pretrained),
        "use_ema": bool(ema is not None),
        "epochs_run": len(history), "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "best_epoch_raw": best_epoch_raw if ema is not None else None,
        "best_validation_loss_raw": best_validation_loss_raw if ema is not None else None,
        "train_cases": len(train_indices), "validation_cases": len(validation_indices),
        "test_cases": len(test_indices),
    }
    (args.output / "run.json").write_text(json.dumps(run_metadata, indent=2))
    print(f"Done. Best epoch {best_epoch + 1}, validation loss {best_validation_loss:.4f}")


if __name__ == "__main__":
    main()
