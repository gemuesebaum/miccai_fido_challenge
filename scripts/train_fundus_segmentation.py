#!/usr/bin/env python3
"""Train the independent CF microscope segmentation model."""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    InMemoryNativeFundusDataset, MONAIFundusPatchDataset,
    MultilabelSegmentationLoss, SegmentationTrainer, TrainerConfiguration,
    grouped_scenario_train_validation_test_split,
)
from fido_pipeline.training.models import FundusConvNeXtUNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenarios", nargs="+", required=True)
    parser.add_argument("--test-scenarios", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--presence-balanced-sampling", action="store_true")
    parser.add_argument("--uniform-sampling", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--maximum-sampling-weight", type=float, default=5.0)
    parser.add_argument("--samples-per-case", type=int, default=1)
    args = parser.parse_args()

    def progress(index, total, case_id):
        if index % 50 == 0 or index == total:
            print(f"[CF RAM cache] {index}/{total} last={case_id}", flush=True)

    dataset = InMemoryNativeFundusDataset(args.raw, progress=progress)
    train_indices, validation_indices, test_indices = (
        grouped_scenario_train_validation_test_split(
            dataset.case_ids,
            validation_scenarios=args.validation_scenarios,
            test_scenarios=args.test_scenarios,
        )
    )
    loader_settings = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    sampler = None
    training_dataset = MONAIFundusPatchDataset(
        dataset, train_indices, patch_shape=(512, 512),
        samples_per_case=args.samples_per_case,
        augment=not args.no_augmentation,
    )
    train_loader = DataLoader(
        training_dataset, shuffle=True, **loader_settings,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices), shuffle=False, **loader_settings,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices), shuffle=False, **loader_settings,
    )
    model = FundusConvNeXtUNet(
        len(dataset.class_names), pretrained=not args.no_pretrained,
    )
    loss = MultilabelSegmentationLoss(
        class_weights=(3., .25, 1., .5, .5),
        vessel_index=dataset.class_names.index("vessels"),
        vessel_cldice_weight=.1,
        topk_bce_mix=0.,
        tool_indices=tuple(
            dataset.class_names.index(name)
            for name in ("forceps", "endoilluminator", "cannula")
        ),
        tool_identity_weight=.25,
        tool_union_dice_weight=.25,
        tool_separation_weight=.1,
        tool_separation_radius=2,
    )
    trainer = SegmentationTrainer(
        model, loss,
        TrainerConfiguration(
            epochs=args.epochs, device=args.device,
            encoder_learning_rate=args.encoder_learning_rate,
            head_learning_rate=args.head_learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_patience=args.scheduler_patience,
            scheduler_factor=args.scheduler_factor,
            class_names=dataset.class_names,
            vessel_class_name="vessels",
            tool_class_names=("forceps", "endoilluminator", "cannula"),
            sliding_window_roi_size=(512, 512),
            sliding_window_overlap=.5,
            sliding_window_batch_size=4,
        ),
        args.output,
        augmentation=None,
        validation_projection_modes=("all",),
        run_metadata={
            "command": "train_fundus_segmentation.py",
            "model": "fundus_convnext_tiny_unet",
            "raw_root": str(args.raw.resolve()),
            "dataset_cases": len(dataset),
            "training_cases": len(train_indices),
            "validation_cases": len(validation_indices),
            "test_cases": len(test_indices),
            "training_case_ids": [dataset.case_ids[index] for index in train_indices],
            "validation_case_ids": [dataset.case_ids[index] for index in validation_indices],
            "test_case_ids": [dataset.case_ids[index] for index in test_indices],
            "validation_scenarios": args.validation_scenarios,
            "test_scenarios": args.test_scenarios,
            "class_names": dataset.class_names,
            "cache_shape": dataset.cache_shape,
            "ram_cache_bytes": dataset.cache_bytes,
            "sampling": "monai_class_aware_native_patches",
            "samples_per_case": args.samples_per_case,
            "monai_patch_configuration": {
                "patch_shape": [512, 512],
                "sampling_weights": {
                    "background": .05, "vessels": 4., "ilm": 1., "tools": 3.,
                },
                "augmentation_enabled": not args.no_augmentation,
                "sliding_window_overlap": .5,
                "sliding_window_blending": "gaussian",
            },
            "maximum_sampling_weight": args.maximum_sampling_weight,
        },
    )
    trainer.fit(train_loader, validation_loader, test_loader)


if __name__ == "__main__":
    main()
