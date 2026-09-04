#!/usr/bin/env python3
"""Train fundus, fixed-projection OCT, or hybrid raw-OCT segmentation."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fido_pipeline.training import (
    ExclusiveClassSegmentationLoss, InMemoryNativeFundusDataset, InMemoryNativeOCTProjectionDataset,
    InMemoryOCTProjectionDataset, MultilabelSegmentationLoss,
    MONAIOCTAugmentedDataset,
    OCTAugmentationConfiguration, OCTSegmentationDataset,
    OCTSegmentationAugmentation, SegmentationTrainer,
    TrainerConfiguration, SHARED_GEOMETRY, fraction_train_validation_split,
    grouped_scenario_split,
    grouped_scenario_train_validation_test_split,
    hybrid_scenario_train_validation_test_split,
    presence_balanced_sampler, TargetSubsetDataset,
)
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusHighResolutionToolUnionConvNeXtUNet, FundusNNUNetV2,
    FundusHighResolutionToolExtentConvNeXtUNet, FundusNNUNetV2ToolExtent, FSGNet,
    OCTEnfaceConvNeXtUNet, OCTHybridConvNeXtUNet, OCTProjectionConvNeXtUNet,
)
from fido_pipeline.training.datasets import OCT_PROJECTION_PRESETS, oct_projection_preset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=(
            "fundus", "oct_enface", "oct_native_enface", "oct_projection", "oct_hybrid",
        )
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--fundus-mask-cache", type=Path,
        default=Path("data/processed/semantic_masks_v1/fundus_masks.npz"),
    )
    parser.add_argument(
        "--oct-mask-cache", type=Path,
        default=Path("data/processed/semantic_masks_v1/oct_masks.npz"),
    )
    parser.add_argument("--oct-projection-cache", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("data/fido_data"))
    parser.add_argument("--oct-targets", type=Path, default=Path("data/training/oct_targets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenarios", nargs="+")
    parser.add_argument("--test-scenarios", nargs="+")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--scheduler-factor", type=float, default=.5)
    parser.add_argument("--optimizer", choices=("adamw", "sgd_nesterov"), default="adamw")
    parser.add_argument("--scheduler", choices=("plateau", "poly", "cosine"), default="plateau")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--enface-model-variant", choices=(
            "standard", "high_resolution", "high_resolution_tool_union",
            "high_resolution_tool_extent", "fsg_net", "nnunet_v2",
            "nnunet_v2_tool_extent",
        ),
        default="standard",
    )
    parser.add_argument(
        "--augmentation-shape", type=int, nargs=2, default=(128, 512),
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument("--uniform-sampling", action="store_true")
    parser.add_argument("--maximum-sampling-weight", type=float, default=5.0)
    parser.add_argument("--vessel-cldice-weight", type=float, default=0.1)
    parser.add_argument("--split-mode", choices=("scenario", "hybrid", "fraction"), default="scenario")
    parser.add_argument("--validation-fraction", type=float, default=.15)
    parser.add_argument(
        "--loss-profile",
        choices=("control", "object_union", "tool_extent", "background_softmax"),
        default="control",
    )
    parser.add_argument(
        "--background-weight", type=float, default=1.0,
        help="Softmax class weight on the background reference class (background_softmax only).",
    )
    parser.add_argument("--photometric-identity-probability", type=float, default=.15)
    parser.add_argument(
        "--augmentation-backend", choices=("cpu", "gpu"), default="cpu",
        help=(
            "cpu: MONAI CPU-worker transforms, consistent with the fundus "
            "pipeline (default). gpu: the older OCTSegmentationAugmentation "
            "batched GPU module, kept as a fallback reference."
        ),
    )
    parser.add_argument(
        "--segmentation-task",
        choices=("all", "tools", "vessels", "tools_no_ilm", "vessel_ilm"), default="all",
        help="Train all channels or a task-specific OCT model.",
    )
    parser.add_argument(
        "--projection-preset", choices=tuple(OCT_PROJECTION_PRESETS),
        default="mean_std_max",
    )
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.model == "fundus":
        if not args.fundus_mask_cache.is_file():
            raise FileNotFoundError(f"required semantic mask cache not found: {args.fundus_mask_cache}")
        dataset = InMemoryNativeFundusDataset(
            args.raw, semantic_mask_cache=args.fundus_mask_cache,
        )
        model = FundusConvNeXtUNet(len(dataset.class_names), pretrained=not args.no_pretrained)
    elif args.model in ("oct_enface", "oct_native_enface"):
        def progress(index, total, case_id):
            if index % 50 == 0 or index == total:
                print(f"[RAM cache] {index}/{total} last={case_id}", flush=True)
        if args.model == "oct_native_enface" and not args.oct_mask_cache.is_file():
            raise FileNotFoundError(f"required semantic mask cache not found: {args.oct_mask_cache}")
        dataset = (
            InMemoryNativeOCTProjectionDataset(
                args.raw, projection_specs=oct_projection_preset(args.projection_preset),
                semantic_mask_cache=args.oct_mask_cache,
                projection_cache=args.oct_projection_cache, progress=progress,
            )
            if args.model == "oct_native_enface"
            else InMemoryOCTProjectionDataset(args.raw, args.oct_targets, progress=progress)
        )
        class_names = getattr(dataset, "class_names", (
            "vessels", "ilm", "forceps", "endoilluminator", "cannula",
        ))
        task_classes = {
            "all": tuple(class_names),
            "tools": tuple(name for name in class_names if name != "vessels"),
            "vessels": ("vessels",),
            # Occlusion-aware regrouping (see prepare_semantic_mask_cache.py):
            # ilm (fovea marker) is not visually confusable with vessels, so it
            # moves in with the plain-BCE registration-landmark model instead
            # of the tool-identity model.
            "tools_no_ilm": tuple(name for name in class_names if name not in ("vessels", "ilm")),
            "vessel_ilm": tuple(name for name in ("vessels", "ilm") if name in class_names),
        }[args.segmentation_task]
        if args.segmentation_task != "all":
            dataset = TargetSubsetDataset(dataset, task_classes)
            class_names = dataset.class_names
        model_class = {
            "standard": OCTEnfaceConvNeXtUNet,
            "high_resolution": FundusHighResolutionConvNeXtUNet,
            "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
            "high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
            "fsg_net": FSGNet,
            "nnunet_v2": FundusNNUNetV2,
            "nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
        }[args.enface_model_variant]
        model_arguments = dict(pretrained=not args.no_pretrained)
        if args.enface_model_variant in (
            "high_resolution_tool_union", "high_resolution_tool_extent",
            "nnunet_v2_tool_extent",
        ):
            if args.segmentation_task not in ("tools", "tools_no_ilm"):
                parser.error(f"{args.enface_model_variant} is only valid for the tools/tools_no_ilm task")
            if args.loss_profile == "background_softmax":
                parser.error(
                    "background_softmax expects a plain per-pixel logit tensor "
                    f"and is incompatible with {args.enface_model_variant}'s structured dict output"
                )
            model_arguments["tool_indices"] = tuple(
                class_names.index(name)
                for name in ("forceps", "endoilluminator", "cannula")
                if name in class_names
            )
        model = model_class(len(class_names), **model_arguments)
    else:
        dataset = OCTSegmentationDataset(args.raw, args.oct_targets)
        model_type = OCTHybridConvNeXtUNet if args.model == "oct_hybrid" else OCTProjectionConvNeXtUNet
        model = model_type(5, pretrained=not args.no_pretrained)
    if args.train_all:
        train_indices = list(range(len(dataset)))
        valid_indices, test_indices = [], []
    elif args.split_mode == "fraction":
        train_indices, valid_indices = fraction_train_validation_split(
            dataset.case_ids, validation_fraction=args.validation_fraction, seed=args.seed,
        )
        test_indices = []
    elif args.test_scenarios:
        train_indices, valid_indices, test_indices = (
            hybrid_scenario_train_validation_test_split(
                dataset.case_ids, test_scenarios=args.test_scenarios,
                validation_fraction=args.validation_fraction, seed=args.seed,
            ) if args.split_mode == "hybrid" else
            grouped_scenario_train_validation_test_split(
                dataset.case_ids, validation_scenarios=args.validation_scenarios,
                test_scenarios=args.test_scenarios,
            )
        )
    else:
        if not args.validation_scenarios:
            parser.error("validation scenarios are required unless --train-all is used")
        train_indices, valid_indices = grouped_scenario_split(
            dataset.case_ids, validation_scenarios=args.validation_scenarios
        )
        test_indices = []
    oct_enface = args.model in ("oct_enface", "oct_native_enface")
    loader_settings = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    sampler = None if args.uniform_sampling else presence_balanced_sampler(
        dataset, train_indices, maximum_weight=args.maximum_sampling_weight,
    )
    training_dataset = (
        MONAIOCTAugmentedDataset(
            dataset, train_indices, output_shape=tuple(args.augmentation_shape),
            augment=not args.no_augmentation,
            photometric_identity_probability=args.photometric_identity_probability,
        )
        if oct_enface and args.augmentation_backend == "cpu"
        else Subset(dataset, train_indices)
    )
    train_loader = DataLoader(
        training_dataset, sampler=sampler,
        shuffle=sampler is None, **loader_settings,
    )
    valid_loader = (
        DataLoader(Subset(dataset, valid_indices), shuffle=False, **loader_settings)
        if valid_indices else None
    )
    test_loader = (
        DataLoader(Subset(dataset, test_indices), shuffle=False, **loader_settings)
        if test_indices else None
    )
    class_names = tuple(getattr(dataset, "class_names", (
        "vessels", "ilm", "forceps", "endoilluminator", "cannula",
    )))
    native = args.model == "oct_native_enface"
    vessel_name = "label_3" if native and "label_3" in class_names else "vessels"
    has_vessels = vessel_name in class_names
    vessel_index = class_names.index(vessel_name) if has_vessels else 0
    canonical_oct_weights = {
        "vessels": 3.0, "ilm": .25, "forceps": 1.0, "endoilluminator": .5, "cannula": .5,
    }
    class_weights = (
        tuple(1.0 for _ in class_names) if native
        else tuple(canonical_oct_weights[name] for name in class_names)
    )
    deep_supervision_weights = {
        "standard": (1., .5, .25),
        "high_resolution": (1., .5, .25, .125, .0625),
        "high_resolution_tool_union": (1., .5, .25, .125, .0625),
        "high_resolution_tool_extent": (1., .5, .25, .125, .0625),
        "fsg_net": (1., .5, .25),
        "nnunet_v2": (8 / 15, 4 / 15, 2 / 15, 1 / 15, 0.),
        "nnunet_v2_tool_extent": (8 / 15, 4 / 15, 2 / 15, 1 / 15, 0.),
    }[args.enface_model_variant] if args.model in ("oct_enface", "oct_native_enface") else (1., .25, 0.)
    tool_indices = tuple(
        class_names.index(name)
        for name in ("forceps", "endoilluminator", "cannula")
        if name in class_names
    )
    loss = ExclusiveClassSegmentationLoss(
        class_weights=class_weights,
        background_weight=args.background_weight,
        deep_supervision_weights=deep_supervision_weights,
    ) if args.loss_profile == "background_softmax" else MultilabelSegmentationLoss(
        class_weights=class_weights, vessel_index=vessel_index, topk_fraction=.15,
        vessel_cldice_weight=(
            max(args.vessel_cldice_weight, .2)
            if has_vessels and args.loss_profile == "object_union"
            else args.vessel_cldice_weight if has_vessels else 0.
        ),
        vessel_boundary_weight=.1 if has_vessels and args.loss_profile == "object_union" else 0.,
        topk_bce_mix=.2 if args.loss_profile == "object_union" else 0.,
        tool_indices=(
            tool_indices if args.loss_profile in ("object_union", "tool_extent") else ()
        ),
        tool_identity_weight=.1 if args.loss_profile == "object_union" else 0.,
        tool_object_identity_weight=.1 if args.loss_profile == "object_union" else 0.,
        tool_union_dice_weight=.35 if args.loss_profile == "object_union" else 0.,
        tool_union_bce_weight=.2 if args.loss_profile == "object_union" else 0.,
        tool_separation_weight=0.,
        deep_supervision_weights=deep_supervision_weights,
        structured_tool_extent_weight=.4 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_boundary_weight=.2 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_identity_weight=.2 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_identity_dice_weight=.2 if args.loss_profile == "tool_extent" else 0.,
    )
    trainer = SegmentationTrainer(
        model, loss,
        TrainerConfiguration(
            epochs=args.epochs, device=args.device,
            input_shape=(
                tuple(args.augmentation_shape) if oct_enface else (512, 512)
            ),
            input_channel_names=(
                tuple(getattr(dataset, "projection_names", ())) if oct_enface else None
            ),
            encoder_learning_rate=args.encoder_learning_rate,
            head_learning_rate=args.head_learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_patience=args.scheduler_patience,
            scheduler_factor=args.scheduler_factor,
            optimizer=args.optimizer, scheduler=args.scheduler,
            warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
            use_ema=not args.no_ema,
            probability_activation=(
                "background_reference_softmax" if args.loss_profile == "background_softmax"
                else "sigmoid"
            ),
            scheduler_monitor="validation_loss",
            class_names=class_names,
            vessel_class_name=vessel_name if has_vessels else None,
            tool_class_names=(
                tuple(name for name in ("forceps", "endoilluminator", "cannula") if name in class_names)
                if native else ("forceps", "endoilluminator", "cannula")
            ),
        ),
        args.output,
        # CPU backend augments inside training_dataset above (MONAIOCTAugmentedDataset);
        # the trainer gets no GPU augmentation module in that case. GPU backend
        # is kept exactly as it was, restricted to segmentation_task=="vessels"
        # only, since that pipeline warps the whole image with no per-sample
        # ilm/tool content check.
        augmentation=(
            OCTSegmentationAugmentation(OCTAugmentationConfiguration(
                output_shape=tuple(args.augmentation_shape),
                elastic_probability=(
                    SHARED_GEOMETRY.vessel_elastic_probability
                    if args.segmentation_task == "vessels" else 0.
                ),
                maximum_elastic_displacement_px=(
                    SHARED_GEOMETRY.vessel_maximum_displacement_px_at_512
                    if args.segmentation_task == "vessels" else 0.
                ),
                photometric_identity_probability=args.photometric_identity_probability,
            ))
            if oct_enface and args.augmentation_backend == "gpu" and not args.no_augmentation
            else None
        ),
        validation_projection_modes=(
            ("all", "mean_repeated", "std_repeated", "max_repeated")
            if oct_enface else ("all",)
        ),
        run_metadata={
            "command": "train_segmentation.py",
            "seed": args.seed,
            "training_mode": "all_data_fixed_epochs" if args.train_all else "development_split",
            "model": args.model,
            "segmentation_task": args.segmentation_task,
            "split_mode": args.split_mode,
            "validation_fraction": args.validation_fraction,
            "loss_profile": args.loss_profile,
            "enface_model_variant": args.enface_model_variant if oct_enface else None,
            "augmentation_backend": args.augmentation_backend if oct_enface else None,
            "upstream_model": ({
                "repository": FSGNet.upstream_repository,
                "commit": FSGNet.upstream_commit,
                "adaptations": "terminal sigmoid removed; multilabel logits and project deep supervision",
            } if oct_enface and args.enface_model_variant == "fsg_net" else None),
            "augmentation_shape": list(args.augmentation_shape) if oct_enface else None,
            "deep_supervision_weights": list(deep_supervision_weights),
            "background_weight": (
                args.background_weight if args.loss_profile == "background_softmax" else None
            ),
            "projection_preset": args.projection_preset if oct_enface else None,
            "vessel_cldice_weight": args.vessel_cldice_weight,
            "raw_root": str(args.raw.resolve()),
            "semantic_mask_cache": (
                str(args.fundus_mask_cache.resolve()) if args.model == "fundus"
                else str(args.oct_mask_cache.resolve()) if native else None
            ),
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
    if args.train_all:
        trainer.fit_fixed_epochs(train_loader)
    else:
        trainer.fit(train_loader, valid_loader, test_loader)


if __name__ == "__main__":
    main()
