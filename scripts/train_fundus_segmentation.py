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
    ExclusiveClassSegmentationLoss, InMemoryNativeFundusDataset, MONAIFundusPatchDataset,
    MultilabelSegmentationLoss, SegmentationTrainer, TrainerConfiguration,
    TargetSubsetDataset, fraction_train_validation_split,
    grouped_scenario_train_validation_test_split,
    hybrid_scenario_train_validation_test_split,
    SHARED_GEOMETRY,
)
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusHighResolutionToolUnionConvNeXtUNet,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine,
    FundusNNUNetV2VesselRest, FundusNNUNetV2ToolExtent,
    FundusSAM2UNet,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--mask-cache", type=Path,
        default=Path("data/processed/semantic_masks_v1/fundus_masks.npz"),
        help="Precomputed canonical fundus semantic targets (required).",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenarios", nargs="+")
    parser.add_argument("--test-scenarios", nargs="+")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--sam2-checkpoint", type=Path)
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
    parser.add_argument(
        "--segmentation-task",
        choices=("all", "tools", "vessels", "tools_no_ilm", "vessel_ilm"),
        default="all",
    )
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
    parser.add_argument("--spatial-strategy", choices=("sliding", "full"), default="sliding")
    parser.add_argument(
        "--sampling-regime", choices=("random", "weighted", "structured"),
        default="weighted",
    )
    parser.add_argument(
        "--augmentation-profile", choices=("hard", "hard_v2", "nnunet_v2"), default="hard",
    )
    parser.add_argument("--photometric-identity-probability", type=float, default=.15)
    parser.add_argument(
        "--model-variant",
        choices=(
            "standard", "high_resolution", "nnunet_v2_faithful",
            "high_resolution_tool_union",
            "high_resolution_tool_extent", "fsg_net",
            "nnunet_modern", "nnunet_modern_vessel_rest",
            "nnunet_modern_class_refine",
            "nnunet_v2_tool_extent",
            "sam2_unet",
        ),
        default="standard",
    )
    parser.add_argument(
        "--backbone", choices=("tiny", "small"), default="tiny",
        help="ConvNeXt variant for the *ConvNeXtUNet model families (Small shares "
        "Tiny's channel widths, only stage 3 goes 9->27 blocks).",
    )
    parser.add_argument(
        "--global-context", action="store_true",
        help="Broadcast a global-average-pooled summary of the deepest feature map "
        "back into every spatial location there (*ConvNeXtUNet families only).",
    )
    parser.add_argument(
        "--stem", choices=("patchify", "soft"), default="patchify",
        help="'soft' replaces the encoder's 4x4/stride-4 patchify stem with two "
        "stride-2 convs, fusing a genuine semantic stride-2 feature into the "
        "high-resolution decoder's half-scale skip (high_resolution* variants only).",
    )
    parser.add_argument(
        "--tool-object-tip-weight", type=float, default=0.0,
        help="Extra per-pixel CE weight (background_softmax only) biased toward "
        "each tool object's point farthest from the frame border -- a proxy for "
        "the instrument tip, which is what should drive identity, not the handle.",
    )
    parser.add_argument("--tip-focus-strength", type=float, default=3.0)
    parser.add_argument(
        "--tool-cldice-weight", type=float, default=0.0,
        help="clDice topology loss over the tool union (background_softmax only).",
    )
    parser.add_argument(
        "--tool-boundary-weight", type=float, default=0.0,
        help="Boundary-overlap loss over the tool union (background_softmax only).",
    )
    parser.add_argument(
        "--tool-skeleton-recall-weight", type=float, default=0.0,
        help="Skeleton Recall Loss (Kirchhoff et al., MICCAI 2024) over the tool "
        "union: recall evaluated only at the GT skeleton's fixed pixel locations, "
        "with no differentiable skeletonization of the prediction, so a fat "
        "prediction can't satisfy it the way it can satisfy clDice "
        "(background_softmax only).",
    )
    parser.add_argument(
        "--tool-signed-boundary-weight", type=float, default=0.0,
        help="Boundary loss (Kervadec et al., 2019, 'Boundary loss for highly "
        "unbalanced segmentation'): predicted probability weighted by the GT's "
        "signed distance transform (positive outside, negative inside), unlike "
        "--tool-boundary-weight's binary boundary-strip Dice, this scales with "
        "how far outside the true boundary probability mass sits "
        "(background_softmax only).",
    )
    parser.add_argument(
        "--tool-thinness-bce-weight", type=float, default=0.0,
        help="Extra per-pixel CE weight biased toward pixels with small local "
        "clearance (distance to the mask boundary), capped at "
        "--thinness-cap-px -- geometry-local unlike --tool-object-tip-weight's "
        "class-wide anchor-to-farthest-point weighting, so it can't inflate an "
        "already-thin shaft the way that term does (background_softmax only).",
    )
    parser.add_argument("--thinness-focus-strength", type=float, default=3.0)
    parser.add_argument("--thinness-cap-px", type=float, default=6.0)
    parser.add_argument(
        "--tool-focal-tversky-weight", type=float, default=0.0,
        help="Focal Tversky Loss (Abraham & Khan, 2019) over the tool union: "
        "Tversky index with alpha/beta favoring recall (missed pixels cost more "
        "than extra pixels), raised to a focusing exponent that additionally "
        "amplifies loss on hard, already-hard-to-hit regions like a thin tip "
        "(background_softmax only).",
    )
    parser.add_argument("--focal-tversky-alpha", type=float, default=0.3)
    parser.add_argument("--focal-tversky-beta", type=float, default=0.7)
    parser.add_argument("--focal-tversky-gamma", type=float, default=0.75)
    parser.add_argument(
        "--tip-zoom-probability", type=float, default=0.0,
        help="Probability of replacing a full-frame tool sample with a crop zoomed "
        "on the tip proxy above, upsampled back to full frame size (tools_no_ilm "
        "with --spatial-strategy full only; purely additive to full-frame samples).",
    )
    parser.add_argument("--tip-zoom-crop-size", type=int, default=384)
    args = parser.parse_args()
    # Tools need the complete frame to judge full instrument extent -- a
    # random crop could cut off the object the identity decision depends on.
    # vessel_ilm instead uses native-resolution CROPS (like the old
    # vessels-only task) so vessel boundary precision isn't sacrificed; the
    # rare ilm landmark is kept from being missed via a guaranteed-present
    # crop category (see MONAIFundusPatchDataset categories= below) rather
    # than by training on the downsampled full frame.
    small_object_task = args.segmentation_task in ("tools", "tools_no_ilm")
    # tools_no_ilm additionally skips the trainer's own resize-to-512 step:
    # the network sees the true native full frame, downsampled only
    # implicitly through its own strided/pooling layers, so it never loses
    # the complete tool extent to an explicit fixed-canvas resize.
    skip_trainer_resize = args.segmentation_task == "tools_no_ilm"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    def progress(index, total, case_id):
        if index % 50 == 0 or index == total:
            print(f"[CF RAM cache] {index}/{total} last={case_id}", flush=True)

    if not args.mask_cache.is_file():
        raise FileNotFoundError(
            f"required fundus semantic mask cache not found: {args.mask_cache}. "
            "Run scripts/prepare_semantic_mask_cache.py first."
        )
    complete_dataset = InMemoryNativeFundusDataset(
        args.raw, semantic_mask_cache=args.mask_cache, progress=progress,
    )
    task_classes = {
        "all": complete_dataset.class_names,
        "tools": ("ilm", "forceps", "endoilluminator", "cannula"),
        "vessels": ("vessels",),
        # Occlusion-aware regrouping: ilm (fovea marker) is not visually
        # confusable with vessels, so it moves in with the plain-BCE
        # registration-landmark model instead of the tool-identity model.
        # forceps/endoilluminator/cannula ARE mutually confusable, so
        # "tools_no_ilm" is exactly the set that needs softmax exclusivity.
        "tools_no_ilm": ("forceps", "endoilluminator", "cannula"),
        "vessel_ilm": ("vessels", "ilm"),
    }[args.segmentation_task]
    dataset = (
        complete_dataset if args.segmentation_task == "all"
        else TargetSubsetDataset(complete_dataset, task_classes)
    )
    if args.train_all:
        train_indices = list(range(len(dataset)))
        validation_indices, test_indices = [], []
    elif args.split_mode == "fraction":
        train_indices, validation_indices = fraction_train_validation_split(
            dataset.case_ids, validation_fraction=args.validation_fraction, seed=args.seed,
        )
        test_indices = []
    else:
        if not args.validation_scenarios or not args.test_scenarios:
            parser.error("validation and test scenarios are required unless --train-all is used")
        train_indices, validation_indices, test_indices = (
            hybrid_scenario_train_validation_test_split(
                dataset.case_ids, test_scenarios=args.test_scenarios,
                validation_fraction=args.validation_fraction, seed=args.seed,
            ) if args.split_mode == "hybrid" else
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
    effective_spatial_strategy = (
        "full" if small_object_task else args.spatial_strategy
    )
    training_shape = (
        tuple(dataset[0]["input"].shape[-2:])
        if effective_spatial_strategy == "full" else (512, 512)
    )
    training_dataset = MONAIFundusPatchDataset(
        dataset, train_indices, patch_shape=training_shape,
        samples_per_case=args.samples_per_case,
        augment=not args.no_augmentation,
        augmentation_profile=args.augmentation_profile,
        sampling_regime=args.sampling_regime,
        photometric_identity_probability=args.photometric_identity_probability,
        preserve_full_frame=small_object_task,
        categories=(
            ("ilm", "major_vessel") if args.segmentation_task == "vessel_ilm" else None
        ),
        tip_zoom_probability=args.tip_zoom_probability,
        tip_zoom_crop_size=args.tip_zoom_crop_size,
    )
    train_loader = DataLoader(
        training_dataset, shuffle=True, **loader_settings,
    )
    validation_loader = (
        DataLoader(Subset(dataset, validation_indices), shuffle=False, **loader_settings)
        if validation_indices else None
    )
    test_loader = (
        DataLoader(Subset(dataset, test_indices), shuffle=False, **loader_settings)
        if test_indices else None
    )
    model_class = {
        "standard": FundusConvNeXtUNet,
        "high_resolution": FundusHighResolutionConvNeXtUNet,
        "high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
        "high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
        "fsg_net": FSGNet,
        "nnunet_v2_faithful": FundusNNUNetV2,
        "nnunet_modern": FundusNNUNetV2,
        "nnunet_modern_vessel_rest": FundusNNUNetV2VesselRest,
        "nnunet_modern_class_refine": FundusNNUNetV2ClassRefine,
        "nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
        "sam2_unet": FundusSAM2UNet,
    }[args.model_variant]
    tool_indices = tuple(
        dataset.class_names.index(name)
        for name in ("forceps", "endoilluminator", "cannula")
        if name in dataset.class_names
    )
    model_arguments = dict(pretrained=not args.no_pretrained)
    if args.model_variant == "sam2_unet":
        model_arguments["checkpoint_path"] = args.sam2_checkpoint
    convnext_variants = (
        "standard", "high_resolution", "high_resolution_tool_union", "high_resolution_tool_extent",
    )
    high_resolution_variants = (
        "high_resolution", "high_resolution_tool_union", "high_resolution_tool_extent",
    )
    if args.model_variant in convnext_variants:
        model_arguments["backbone"] = args.backbone
        model_arguments["global_context"] = args.global_context
    elif args.backbone != "tiny" or args.global_context:
        parser.error("--backbone/--global-context only apply to *ConvNeXtUNet model variants")
    if args.model_variant in high_resolution_variants:
        model_arguments["stem"] = args.stem
    elif args.stem != "patchify":
        parser.error("--stem only applies to high_resolution* model variants")
    if args.tip_zoom_probability and not (
        args.segmentation_task == "tools_no_ilm" and effective_spatial_strategy == "full"
    ):
        parser.error("--tip-zoom-probability requires tools_no_ilm with the full spatial strategy")
    if (
        args.tool_object_tip_weight or args.tool_cldice_weight or args.tool_boundary_weight
        or args.tool_skeleton_recall_weight or args.tool_signed_boundary_weight
        or args.tool_thinness_bce_weight or args.tool_focal_tversky_weight
    ) and args.loss_profile != "background_softmax":
        parser.error(
            "--tool-object-tip-weight/--tool-cldice-weight/--tool-boundary-weight/"
            "--tool-skeleton-recall-weight/--tool-signed-boundary-weight/"
            "--tool-thinness-bce-weight/--tool-focal-tversky-weight "
            "only apply to loss-profile=background_softmax"
        )
    if args.model_variant in (
        "high_resolution_tool_union", "high_resolution_tool_extent", "nnunet_v2_tool_extent",
    ):
        if args.segmentation_task not in ("tools", "tools_no_ilm"):
            parser.error(f"{args.model_variant} is only valid for the tools/tools_no_ilm task")
        if args.loss_profile == "background_softmax":
            parser.error(
                "background_softmax expects a plain per-pixel logit tensor "
                f"and is incompatible with {args.model_variant}'s structured dict output"
            )
        model_arguments["tool_indices"] = tool_indices
    model = model_class(len(dataset.class_names), **model_arguments)
    deep_supervision_weights = (
        (8 / 15, 4 / 15, 2 / 15, 1 / 15, 0.)
        if args.model_variant.startswith("nnunet")
        else (1., .5, .25) if args.model_variant in ("fsg_net", "sam2_unet")
        else ((1., .5, .25, .125, .0625) if args.model_variant != "standard" else (1., .5, .25))
    )
    canonical_weights = dict(zip(
        complete_dataset.class_names, tuple(args.class_weights), strict=True,
    ))
    selected_weights = tuple(canonical_weights[name] for name in dataset.class_names)
    has_vessels = "vessels" in dataset.class_names
    loss = ExclusiveClassSegmentationLoss(
        class_weights=selected_weights,
        background_weight=args.background_weight,
        deep_supervision_weights=deep_supervision_weights,
        tool_indices=tool_indices,
        tool_object_tip_weight=args.tool_object_tip_weight,
        tip_focus_strength=args.tip_focus_strength,
        tool_cldice_weight=args.tool_cldice_weight,
        tool_boundary_weight=args.tool_boundary_weight,
        tool_skeleton_recall_weight=args.tool_skeleton_recall_weight,
        tool_signed_boundary_weight=args.tool_signed_boundary_weight,
        tool_thinness_bce_weight=args.tool_thinness_bce_weight,
        thinness_focus_strength=args.thinness_focus_strength,
        thinness_cap_px=args.thinness_cap_px,
        tool_focal_tversky_weight=args.tool_focal_tversky_weight,
        focal_tversky_alpha=args.focal_tversky_alpha,
        focal_tversky_beta=args.focal_tversky_beta,
        focal_tversky_gamma=args.focal_tversky_gamma,
    ) if args.loss_profile == "background_softmax" else MultilabelSegmentationLoss(
        class_weights=selected_weights,
        vessel_index=dataset.class_names.index("vessels") if has_vessels else 0,
        vessel_cldice_weight=(
            max(args.vessel_cldice_weight, .2)
            if has_vessels and args.loss_profile == "object_union"
            else args.vessel_cldice_weight if has_vessels else 0.
        ),
        vessel_boundary_weight=(
            max(args.vessel_boundary_weight, .1)
            if has_vessels and args.loss_profile == "object_union"
            else args.vessel_boundary_weight
        ),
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
        auxiliary_cldice=False,
        structured_tool_extent_weight=.4 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_boundary_weight=.2 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_identity_weight=.2 if args.loss_profile == "tool_extent" else 0.,
        structured_tool_identity_dice_weight=.2 if args.loss_profile == "tool_extent" else 0.,
    )
    trainer = SegmentationTrainer(
        model, loss,
        TrainerConfiguration(
            epochs=args.epochs, device=args.device,
            resize_input=not skip_trainer_resize,
            encoder_learning_rate=args.encoder_learning_rate,
            head_learning_rate=args.head_learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            scheduler_patience=args.scheduler_patience,
            scheduler_factor=args.scheduler_factor,
            optimizer=args.optimizer, scheduler=args.scheduler,
            warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
            use_ema=not args.no_ema,
            calibrate_validation_thresholds=not args.train_all,
            probability_activation=(
                "background_reference_softmax" if args.loss_profile == "background_softmax"
                else "sigmoid"
            ),
            scheduler_monitor="validation_loss",
            class_names=dataset.class_names,
            vessel_class_name="vessels" if has_vessels else None,
            tool_class_names=("forceps", "endoilluminator", "cannula"),
            sliding_window_roi_size=(
                (512, 512) if effective_spatial_strategy == "sliding" else None
            ),
            sliding_window_overlap=.5,
            sliding_window_batch_size=4,
        ),
        args.output,
        augmentation=None,
        validation_projection_modes=("all",),
        run_metadata={
            "command": "train_fundus_segmentation.py",
            "seed": args.seed,
            "training_mode": "all_data_fixed_epochs" if args.train_all else "development_split",
            "model": (
                f"fundus_{args.model_variant}"
            ),
            "model_variant": args.model_variant,
            "backbone": args.backbone,
            "global_context": args.global_context,
            "stem": args.stem,
            "upstream_model": ({
                "repository": FSGNet.upstream_repository,
                "commit": FSGNet.upstream_commit,
                "adaptations": "terminal sigmoid removed; multilabel logits and project deep supervision",
            } if args.model_variant == "fsg_net" else {
                "repository": FundusSAM2UNet.upstream_repository,
                "commit": FundusSAM2UNet.upstream_commit,
                "adaptations": "Hiera-Tiny; multiclass raw logits; project deep supervision",
            } if args.model_variant == "sam2_unet" else None),
            "split_mode": args.split_mode,
            "validation_fraction": args.validation_fraction,
            "loss_profile": args.loss_profile,
            "segmentation_task": args.segmentation_task,
            "spatial_strategy": effective_spatial_strategy,
            "preserve_full_frame": small_object_task,
            "training_shape": list(training_shape),
            "loss_configuration": {
                "bce": "full", "dice_weight": 1.,
                "class_weights": list(selected_weights),
                "vessel_cldice_weight": args.vessel_cldice_weight if has_vessels else 0.,
                "vessel_boundary_weight": args.vessel_boundary_weight,
                "deep_supervision_weights": list(deep_supervision_weights),
                "auxiliary_cldice": False,
                "background_weight": (
                    args.background_weight if args.loss_profile == "background_softmax" else None
                ),
                "tool_object_tip_weight": args.tool_object_tip_weight,
                "tip_focus_strength": args.tip_focus_strength,
                "tool_cldice_weight": args.tool_cldice_weight,
                "tool_boundary_weight": args.tool_boundary_weight,
                "tool_skeleton_recall_weight": args.tool_skeleton_recall_weight,
                "tool_signed_boundary_weight": args.tool_signed_boundary_weight,
                "tool_thinness_bce_weight": args.tool_thinness_bce_weight,
                "thinness_focus_strength": args.thinness_focus_strength,
                "thinness_cap_px": args.thinness_cap_px,
                "tool_focal_tversky_weight": args.tool_focal_tversky_weight,
                "focal_tversky_alpha": args.focal_tversky_alpha,
                "focal_tversky_beta": args.focal_tversky_beta,
                "focal_tversky_gamma": args.focal_tversky_gamma,
            },
            "raw_root": str(args.raw.resolve()),
            "semantic_mask_cache": str(args.mask_cache.resolve()),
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
                "patch_shape": list(training_shape),
                "crop_enabled": args.segmentation_task != "tools",
                "full_frame_preserved": small_object_task,
                "tip_zoom_probability": args.tip_zoom_probability,
                "tip_zoom_crop_size": args.tip_zoom_crop_size,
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
                "photometric_identity_probability": args.photometric_identity_probability,
                "elastic": {
                    "enabled_for": "vessel-only training",
                    "probability": SHARED_GEOMETRY.vessel_elastic_probability,
                    "maximum_displacement_px_at_512": (
                        SHARED_GEOMETRY.vessel_maximum_displacement_px_at_512
                    ),
                    "control_shape": list(SHARED_GEOMETRY.vessel_elastic_control_shape),
                    "localized_radius_fraction": list(
                        SHARED_GEOMETRY.vessel_elastic_radius_fraction_range
                    ),
                    "tool_or_ilm_training": "disabled",
                },
                "sliding_window_overlap": .5,
                "sliding_window_blending": "gaussian",
            },
            "maximum_sampling_weight": args.maximum_sampling_weight,
        },
    )
    if args.train_all:
        trainer.fit_fixed_epochs(train_loader)
    else:
        trainer.fit(train_loader, validation_loader, test_loader)


if __name__ == "__main__":
    main()
