#!/usr/bin/env python3
"""Train the CF or OCT tip/junction heatmap detector.

Reuses ``TipJunctionHeatmapConvNeXtUNet`` -- the same high-resolution
ConvNeXt-UNet architecture the segmentation models use, adapted with a
2-channel (tip, junction) heatmap head plus a presence head -- and
``HeatmapPresenceLoss``. ``SegmentationTrainer`` is deliberately NOT reused
here: its epoch loop and validation-threshold calibration hardcode
Dice-based metrics that don't apply to heatmap regression, so this script
runs its own lightweight loop instead, matching the same conventions where
they still apply (AdamW with differential encoder/head LR, warmup + cosine
decay, gradient clipping, EMA, early stopping on validation loss).

Data: ``scripts/extract_tool_keypoints.py``'s cache
(``data/processed/tool_keypoints_v1/tool_keypoints.jsonl``). Elastic
deformation is disabled (``elastic_probability=0``) -- it would warp the
image without an equal and opposite warp applied to the (currently exact)
point labels, which would only inject noise into the sharpest, most
reliable part of the whole pipeline. Every other augmentation (flip,
affine, photometric/noise) stays on.

Split: ``--test-scenario`` (default Scenario_10) is held out entirely as
test. The remaining 9 scenarios go through
``fraction_train_validation_split`` -- a per-scenario random validation
fraction, no whole scenario withheld -- matching the
``production_ensemble_01`` convention used for the segmentation models.

Usage:
    python scripts/train_tool_keypoints.py --modality oct --output outputs/training/tool_keypoints_01__oct
    python scripts/train_tool_keypoints.py --modality cf  --output outputs/training/tool_keypoints_01__cf
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    HeatmapPresenceLoss, OCTAugmentationConfiguration, OCTSegmentationAugmentation,
    SegmentationAuxiliaryLoss, ToolKeypointDataset, fraction_train_validation_split,
    load_tool_keypoint_records,
)
from fido_pipeline.training.models import (
    TipJunctionHeatmapConvNeXtUNet, TipJunctionSegmentationConvNeXtUNet,
)

DEFAULT_SIGMA = {"cf": 6.0, "oct": 3.0}
DEFAULT_BATCH_SIZE = {"cf": 2, "oct": 16}
DEFAULT_OUTPUT_SHAPE = {"cf": (1024, 1024), "oct": (128, 512)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", choices=("cf", "oct"), required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--projection-cache", type=Path,
        default=Path("data/processed/oct_projections_mean_std_max"),
        help="Precomputed mean/std/max OCT projection cache (required for --modality oct; "
        "raw OCT volumes are pruned on remote once this cache exists).",
    )
    parser.add_argument("--test-scenario", default="Scenario_10")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=None, help="Gaussian heatmap sigma in px")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-4)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--presence-weight", type=float, default=1.0)
    parser.add_argument("--heatmap-weight", type=float, default=1.0)
    parser.add_argument(
        "--segmentation-auxiliary", type=int, default=0,
        help="Add an auxiliary tool-segmentation head (TipJunctionSegmentationConvNeXtUNet), "
        "supervised by --semantic-mask-cache -- forces the shared encoder/decoder to represent "
        "each tool's exact shape (width/boundary), which junction detection needs directly.",
    )
    parser.add_argument(
        "--semantic-mask-cache", type=Path, default=Path("data/processed/semantic_masks_v1"),
        help="Only used when --segmentation-auxiliary 1.",
    )
    parser.add_argument("--segmentation-weight", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--use-ema", type=int, default=1)
    parser.add_argument("--elastic-probability", type=float, default=0.0)
    parser.add_argument(
        "--occlusion-probability", type=float, default=0.0,
        help="Per-sample probability of blanking every currently-present tip (and any junction "
        "it covers) with a random square -- manufactures genuine tip-absent training examples. "
        "A tip is present in nearly every real frame, so without this the presence head has a "
        "stable 'always predict present' local optimum the natural data can't penalize it out of. "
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
    parser.add_argument("--pretrained", type=int, default=1)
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


def build_augmentation(modality: str, output_shape: tuple[int, int], elastic_probability: float):
    if modality == "cf":
        configuration = FundusAugmentationConfiguration(
            output_shape=output_shape, elastic_probability=elastic_probability,
        )
        return FundusSegmentationAugmentation(configuration)
    configuration = OCTAugmentationConfiguration(
        output_shape=output_shape, elastic_probability=elastic_probability,
    )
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
    model, loss_fn, loader, device, *, augmentation=None, optimizer=None,
    gradient_clip_norm: float | None = None, ema: EMA | None = None,
    segmentation_loss_fn=None, segmentation_weight: float = 1.0,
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
        segmentation = (
            batch["segmentation"].to(device, non_blocking=True)
            if segmentation_loss_fn is not None else None
        )

        if training and augmentation is not None:
            # Concatenated onto target so the same geometric warp (bilinear,
            # zero-padded) applies to all of them -- they must stay
            # pixel-aligned with target after flips/rotation/translation.
            # Zero-padded regions get awing_weight/segmentation=0 (wrongly
            # reads as "no loss"/"no tool" instead of the correct baseline),
            # but those same regions also get valid=0 from the identical
            # warp, so both losses' valid-mask already excludes them
            # regardless of what these say there.
            parts = [target, awing_weight]
            if segmentation is not None:
                parts.append(segmentation)
            combined_target = torch.cat(parts, dim=1)
            image, combined_target, valid = augmentation(image, combined_target, valid)
            target, awing_weight = combined_target[:, :2], combined_target[:, 2:4]
            if segmentation is not None:
                segmentation = combined_target[:, 4:]

        with torch.set_grad_enabled(training):
            output = model(image)
            if segmentation_loss_fn is not None:
                heatmap_output, presence_logits, segmentation_output = output
                loss, metrics = loss_fn(
                    (heatmap_output, presence_logits), target, valid, presence, awing_weight,
                )
                segmentation_loss, segmentation_metrics = segmentation_loss_fn(
                    segmentation_output, segmentation, valid,
                )
                loss = loss + segmentation_weight * segmentation_loss
                metrics = {**metrics, **segmentation_metrics, "loss": loss.detach()}
            else:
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

    args.output.mkdir(parents=True, exist_ok=True)
    records = load_tool_keypoint_records(args.keypoints)
    all_case_ids = sorted(records)
    projection_cache = args.projection_cache if args.modality == "oct" else None
    segmentation_auxiliary = bool(args.segmentation_auxiliary)
    full_dataset = ToolKeypointDataset(
        args.raw, records, all_case_ids, modality=args.modality, sigma=sigma,
        projection_cache=projection_cache,
        semantic_mask_cache=args.semantic_mask_cache if segmentation_auxiliary else None,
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

    # Occlusion must never touch validation/test -- a SEPARATE dataset
    # instance (occlusion_probability=0.0) sharing the identical
    # case_ids/records/etc gives byte-identical indexing (construction is
    # pure filtering, no randomness) without occlusion's own randomness
    # leaking into eval. A no-op, cheap extra object when
    # occlusion_probability=0.0 anyway (the common case).
    eval_dataset = full_dataset if args.occlusion_probability <= 0 else ToolKeypointDataset(
        args.raw, records, all_case_ids, modality=args.modality, sigma=sigma,
        projection_cache=projection_cache,
        semantic_mask_cache=args.semantic_mask_cache if segmentation_auxiliary else None,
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

    model_cls = TipJunctionSegmentationConvNeXtUNet if segmentation_auxiliary else TipJunctionHeatmapConvNeXtUNet
    model = model_cls(pretrained=bool(args.pretrained), backbone=args.backbone).to(device)
    loss_fn = HeatmapPresenceLoss(presence_weight=args.presence_weight, heatmap_weight=args.heatmap_weight)
    segmentation_loss_fn = SegmentationAuxiliaryLoss() if segmentation_auxiliary else None
    augmentation = build_augmentation(args.modality, output_shape, args.elastic_probability).to(device)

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
    epochs_without_improvement = 0
    started = time.time()

    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, loss_fn, train_loader, device, augmentation=augmentation,
            optimizer=optimizer, gradient_clip_norm=args.gradient_clip_norm, ema=ema,
            segmentation_loss_fn=segmentation_loss_fn, segmentation_weight=args.segmentation_weight,
        )
        scheduler.step()
        evaluation_model = ema.shadow if ema is not None else model
        validation_metrics = run_epoch(
            evaluation_model, loss_fn, validation_loader, device,
            segmentation_loss_fn=segmentation_loss_fn, segmentation_weight=args.segmentation_weight,
        )

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": scheduler.get_last_lr(),
            "elapsed_s": time.time() - started,
        }
        history.append(row)
        print(
            f"[{epoch + 1}/{args.epochs}] train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_presence_acc={validation_metrics['presence_accuracy']:.3f}"
        )

        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(evaluation_model.state_dict(), args.output / "best.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch + 1})")
                break

    torch.save(evaluation_model.state_dict(), args.output / "final_ema.pt" if ema is not None else args.output / "final.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2))

    if test_loader is not None:
        best_state = torch.load(args.output / "best.pt", map_location=device)
        model.load_state_dict(best_state)
        test_metrics = run_epoch(
            model, loss_fn, test_loader, device,
            segmentation_loss_fn=segmentation_loss_fn, segmentation_weight=args.segmentation_weight,
        )
        (args.output / "test.json").write_text(json.dumps(test_metrics, indent=2))
        print("test:", test_metrics)

    run_metadata = {
        "modality": args.modality, "sigma": sigma, "batch_size": batch_size,
        "projection_cache": str(projection_cache) if projection_cache else None,
        "heatmap_loss": "adaptive_wing",
        "segmentation_auxiliary": segmentation_auxiliary,
        "semantic_mask_cache": str(args.semantic_mask_cache) if segmentation_auxiliary else None,
        "segmentation_weight": args.segmentation_weight if segmentation_auxiliary else None,
        "architecture": model_cls.__name__,
        "output_shape": output_shape, "test_scenario": args.test_scenario,
        "validation_fraction": args.validation_fraction, "seed": args.seed,
        "elastic_probability": args.elastic_probability, "backbone": args.backbone,
        "epochs_run": len(history), "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "train_cases": len(train_indices), "validation_cases": len(validation_indices),
        "test_cases": len(test_indices),
    }
    (args.output / "run.json").write_text(json.dumps(run_metadata, indent=2))
    print(f"Done. Best epoch {best_epoch + 1}, validation loss {best_validation_loss:.4f}")


if __name__ == "__main__":
    main()
