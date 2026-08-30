#!/usr/bin/env python3
"""Train fundus, fixed-projection OCT, or hybrid raw-OCT segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    FundusSegmentationDataset, InMemoryNativeOCTProjectionDataset,
    InMemoryOCTProjectionDataset, MultilabelSegmentationLoss,
    OCTSegmentationDataset, OCTSegmentationAugmentation, SegmentationTrainer,
    TrainerConfiguration, grouped_scenario_split,
    grouped_scenario_train_validation_test_split,
    presence_balanced_sampler,
)
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, OCTEnfaceConvNeXtUNet, OCTHybridConvNeXtUNet,
    OCTProjectionConvNeXtUNet,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=(
            "fundus", "oct_enface", "oct_native_enface", "oct_projection", "oct_hybrid",
        )
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--labels", type=Path, default=Path("data/fido_data"))
    parser.add_argument("--oct-targets", type=Path, default=Path("data/training/oct_targets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenarios", nargs="+", required=True)
    parser.add_argument("--test-scenarios", nargs="+")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--scheduler-factor", type=float, default=.5)
    parser.add_argument("--uniform-sampling", action="store_true")
    parser.add_argument("--maximum-sampling-weight", type=float, default=5.0)
    args = parser.parse_args()
    if args.model == "fundus":
        dataset = FundusSegmentationDataset(args.raw)
        model = FundusConvNeXtUNet(5, pretrained=not args.no_pretrained)
    elif args.model in ("oct_enface", "oct_native_enface"):
        def progress(index, total, case_id):
            if index % 50 == 0 or index == total:
                print(f"[RAM cache] {index}/{total} last={case_id}", flush=True)
        dataset = (
            InMemoryNativeOCTProjectionDataset(args.raw, progress=progress)
            if args.model == "oct_native_enface"
            else InMemoryOCTProjectionDataset(args.raw, args.oct_targets, progress=progress)
        )
        class_names = getattr(dataset, "class_names", (
            "vessels", "ilm", "forceps", "endoilluminator", "cannula",
        ))
        model = OCTEnfaceConvNeXtUNet(len(class_names), pretrained=not args.no_pretrained)
    else:
        dataset = OCTSegmentationDataset(args.raw, args.oct_targets)
        model_type = OCTHybridConvNeXtUNet if args.model == "oct_hybrid" else OCTProjectionConvNeXtUNet
        model = model_type(5, pretrained=not args.no_pretrained)
    if args.test_scenarios:
        train_indices, valid_indices, test_indices = grouped_scenario_train_validation_test_split(
            dataset.case_ids, validation_scenarios=args.validation_scenarios,
            test_scenarios=args.test_scenarios,
        )
    else:
        train_indices, valid_indices = grouped_scenario_split(
            dataset.case_ids, validation_scenarios=args.validation_scenarios
        )
        test_indices = []
    loader_settings = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    sampler = None if args.uniform_sampling else presence_balanced_sampler(
        dataset, train_indices, maximum_weight=args.maximum_sampling_weight,
    )
    train_loader = DataLoader(
        Subset(dataset, train_indices), sampler=sampler,
        shuffle=sampler is None, **loader_settings,
    )
    valid_loader = DataLoader(Subset(dataset, valid_indices), shuffle=False, **loader_settings)
    test_loader = (
        DataLoader(Subset(dataset, test_indices), shuffle=False, **loader_settings)
        if test_indices else None
    )
    class_names = tuple(getattr(dataset, "class_names", (
        "vessels", "ilm", "forceps", "endoilluminator", "cannula",
    )))
    native = args.model == "oct_native_enface"
    vessel_name = "label_3" if native and "label_3" in class_names else "vessels"
    vessel_index = class_names.index(vessel_name)
    class_weights = tuple(1.0 for _ in class_names) if native else (3, .25, 1, .5, .5)
    loss = MultilabelSegmentationLoss(
        class_weights=class_weights, vessel_index=vessel_index, topk_fraction=.15,
    )
    oct_enface = args.model in ("oct_enface", "oct_native_enface")
    trainer = SegmentationTrainer(
        model, loss,
        TrainerConfiguration(
            epochs=args.epochs, device=args.device,
            encoder_learning_rate=args.encoder_learning_rate,
            head_learning_rate=args.head_learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_patience=args.scheduler_patience,
            scheduler_factor=args.scheduler_factor,
            class_names=class_names,
            vessel_class_name=vessel_name,
            tool_class_names=(
                tuple(name for name in ("label_12",) if name in class_names)
                if native else ("forceps", "endoilluminator", "cannula")
            ),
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
        run_metadata={
            "command": "train_segmentation.py",
            "model": args.model,
            "raw_root": str(args.raw.resolve()),
            "target_root": str(args.oct_targets.resolve()) if args.model != "fundus" else None,
            "dataset_cases": len(dataset),
            "training_cases": len(train_indices),
            "validation_cases": len(valid_indices),
            "test_cases": len(test_indices),
            "training_case_ids": [dataset.case_ids[index] for index in train_indices],
            "validation_case_ids": [dataset.case_ids[index] for index in valid_indices],
            "test_case_ids": [dataset.case_ids[index] for index in test_indices],
            "validation_scenarios": args.validation_scenarios,
            "test_scenarios": args.test_scenarios,
            "class_names": class_names,
            "native_label_ids": getattr(dataset, "label_ids", None),
            "projection_names": getattr(dataset, "projection_names", None),
            "ram_cache_bytes": getattr(dataset, "cache_bytes", None),
            "sampling": "uniform" if sampler is None else "presence_balanced",
            "maximum_sampling_weight": args.maximum_sampling_weight,
        },
    )
    trainer.fit(train_loader, valid_loader, test_loader)


if __name__ == "__main__":
    main()
