#!/usr/bin/env python3
"""Train the independent CF microscope segmentation model."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    InMemoryNativeFundusDataset, MONAIFundusPatchDataset,
    MultilabelSegmentationLoss, SegmentationTrainer, TrainerConfiguration,
    grouped_scenario_train_validation_test_split,
)
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine,
    FundusNNUNetV2VesselRest,
)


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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--optimizer", choices=("adamw", "sgd_nesterov"), default="adamw")
    parser.add_argument("--scheduler", choices=("plateau", "poly", "cosine"), default="plateau")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--presence-balanced-sampling", action="store_true")
    parser.add_argument("--uniform-sampling", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--maximum-sampling-weight", type=float, default=5.0)
    parser.add_argument("--samples-per-case", type=int, default=1)
    parser.add_argument(
        "--class-weights", type=float, nargs=5,
        default=(3.0, .25, 1.0, .5, .5),
        metavar=("VESSELS", "ILM", "FORCEPS", "ENDO", "CANNULA"),
    )
    parser.add_argument("--vessel-cldice-weight", type=float, default=0.1)
    parser.add_argument("--vessel-boundary-weight", type=float, default=0.0)
    parser.add_argument("--sampling-regime", choices=("weighted", "structured"), default="weighted")
    parser.add_argument("--augmentation-profile", choices=("hard", "nnunet_v2"), default="hard")
    parser.add_argument(
        "--model-variant",
        choices=(
            "standard", "high_resolution", "nnunet_v2_faithful",
            "nnunet_modern", "nnunet_modern_vessel_rest",
            "nnunet_modern_class_refine",
        ),
        default="standard",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
        augmentation_profile=args.augmentation_profile,
        sampling_regime=args.sampling_regime,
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
    model_class = {
        "standard": FundusConvNeXtUNet,
        "high_resolution": FundusHighResolutionConvNeXtUNet,
        "nnunet_v2_faithful": FundusNNUNetV2,
        "nnunet_modern": FundusNNUNetV2,
        "nnunet_modern_vessel_rest": FundusNNUNetV2VesselRest,
        "nnunet_modern_class_refine": FundusNNUNetV2ClassRefine,
    }[args.model_variant]
    model = model_class(
        len(dataset.class_names), pretrained=not args.no_pretrained,
    )
    deep_supervision_weights = (
        (8 / 15, 4 / 15, 2 / 15, 1 / 15, 0.)
        if args.model_variant.startswith("nnunet")
        else ((1., .5, .25, .125, .0625) if args.model_variant != "standard" else (1., .5, .25))
    )
    loss = MultilabelSegmentationLoss(
        class_weights=tuple(args.class_weights),
        vessel_index=dataset.class_names.index("vessels"),
        vessel_cldice_weight=args.vessel_cldice_weight,
        vessel_boundary_weight=args.vessel_boundary_weight,
        topk_bce_mix=0.,
        tool_indices=(),
        deep_supervision_weights=deep_supervision_weights,
        auxiliary_cldice=False,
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
            optimizer=args.optimizer, scheduler=args.scheduler,
            warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
            use_ema=not args.no_ema,
            scheduler_monitor="validation_loss",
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
            "seed": args.seed,
            "model": (
                f"fundus_{args.model_variant}"
            ),
            "model_variant": args.model_variant,
            "loss_configuration": {
                "bce": "full", "dice_weight": 1.,
                "class_weights": list(args.class_weights),
                "vessel_cldice_weight": args.vessel_cldice_weight,
                "vessel_boundary_weight": args.vessel_boundary_weight,
                "deep_supervision_weights": list(deep_supervision_weights),
                "auxiliary_cldice": False,
            },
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
            "sampling": args.sampling_regime,
            "samples_per_case": args.samples_per_case,
            "monai_patch_configuration": {
                "patch_shape": [512, 512],
                "sampling_regime": args.sampling_regime,
                "structured_categories": (
                    ["tool", "major_vessel", "thin_vessel", "context"]
                    if args.sampling_regime == "structured" else None
                ),
                "sampling_weights": {
                    "background": .05, "vessels": 4., "ilm": 1., "tools": 3.,
                },
                "augmentation_enabled": not args.no_augmentation,
                "profile": args.augmentation_profile,
                "elastic": {
                    "tool_present": "disabled",
                    "weighted_or_major": {"probability": .30, "magnitude_px": [4., 8.]},
                    "thin_vessel": {"probability": .60, "magnitude_px": [8., 14.]},
                    "context": {"probability": .20, "magnitude_px": [4., 8.]},
                },
                "sliding_window_overlap": .5,
                "sliding_window_blending": "gaussian",
            },
            "maximum_sampling_weight": args.maximum_sampling_weight,
        },
    )
    trainer.fit(train_loader, validation_loader, test_loader)


if __name__ == "__main__":
    main()
