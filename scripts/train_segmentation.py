#!/usr/bin/env python3
"""Train fundus, fixed-projection OCT, or hybrid raw-OCT segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    FundusSegmentationDataset, InMemoryOCTProjectionDataset, MultilabelSegmentationLoss,
    OCTSegmentationDataset, OCTSegmentationAugmentation, SegmentationTrainer,
    TrainerConfiguration, grouped_scenario_split,
)
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, OCTEnfaceConvNeXtUNet, OCTHybridConvNeXtUNet,
    OCTProjectionConvNeXtUNet,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=("fundus", "oct_enface", "oct_projection", "oct_hybrid")
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--labels", type=Path, default=Path("data/fido_data"))
    parser.add_argument("--oct-targets", type=Path, default=Path("data/training/oct_targets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenarios", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    args = parser.parse_args()
    if args.model == "fundus":
        dataset = FundusSegmentationDataset(args.raw)
        model = FundusConvNeXtUNet(5, pretrained=not args.no_pretrained)
    elif args.model == "oct_enface":
        def progress(index, total, case_id):
            if index % 50 == 0 or index == total:
                print(f"[RAM cache] {index}/{total} last={case_id}", flush=True)
        dataset = InMemoryOCTProjectionDataset(
            args.raw, args.oct_targets, progress=progress,
        )
        model = OCTEnfaceConvNeXtUNet(5, pretrained=not args.no_pretrained)
    else:
        dataset = OCTSegmentationDataset(args.raw, args.oct_targets)
        model_type = OCTHybridConvNeXtUNet if args.model == "oct_hybrid" else OCTProjectionConvNeXtUNet
        model = model_type(5, pretrained=not args.no_pretrained)
    train_indices, valid_indices = grouped_scenario_split(
        dataset.case_ids, validation_scenarios=args.validation_scenarios
    )
    loader_settings = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(Subset(dataset, train_indices), shuffle=True, **loader_settings)
    valid_loader = DataLoader(Subset(dataset, valid_indices), shuffle=False, **loader_settings)
    loss = MultilabelSegmentationLoss(class_weights=(3, .25, 1, .5, .5))
    oct_enface = args.model == "oct_enface"
    trainer = SegmentationTrainer(
        model, loss,
        TrainerConfiguration(
            epochs=args.epochs, device=args.device,
            encoder_learning_rate=args.encoder_learning_rate,
            head_learning_rate=args.head_learning_rate,
        ),
        args.output,
        augmentation=(
            OCTSegmentationAugmentation()
            if oct_enface and not args.no_augmentation else None
        ),
        validation_projection_modes=(
            ("all", "std_repeated", "mean_repeated", "p10_repeated")
            if oct_enface else ("all",)
        ),
    )
    trainer.fit(train_loader, valid_loader)


if __name__ == "__main__":
    main()
