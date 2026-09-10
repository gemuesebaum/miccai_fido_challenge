#!/usr/bin/env python3
"""Full-dataset benchmark of the validated best v2 configuration (binary
RoMa representation + 10:1 vessels:everything-else Dice weighting -- see
``benchmark_v2_pipeline_binary_mask_dice_10to1.py``, challenge AUC 0.7765 /
37 failures on the full 1214-case population), but with the THREE-LEVEL
cannula ``tool_only`` fallback chain (``cannula_tool_only_method=
"keypoint_ray_then_pca_boundary"``) instead of the usual two-level one:

    keypoint-ray tip detection
      -> (on failure) PCA-boundary (no tip-detection model, notebook 44)
      -> (on failure) plain RoMa/similarity

Unlike the earlier binary-mask/dice-10to1 ablation scripts, this one needs
NO post-hoc monkeypatching -- ``roma_representation``/``dice_class_weights``/
``cannula_tool_only_method`` are now first-class ``PipelineRecipeV2``
fields (see ``mask_registration.v2.recipe``).

Motivation: per-case analysis showed cannula ``tool_only`` cases fall back
from keypoint-ray to plain RoMa 22/33 times (67%) on this population, and
score catastrophically either way (~0.09 mean AUC, 82% failure rate) --
this checks whether inserting the PCA-boundary method as an intermediate
fallback (before giving up to RoMa) recovers any of those cases.

Usage:
    python scripts/benchmark_v2_pipeline_binary_dice10to1_cannula_chain.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections
from benchmark_v2_pipeline import V2ChallengePipelineBenchmarkRunner

from fido_pipeline.benchmarking import json_safe
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2

DICE_CLASS_WEIGHTS_10TO1 = {"vessels": 10.0, "ilm": 1.0, "forceps": 1.0, "endoilluminator": 1.0, "cannula": 1.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_binary_dice10to1_cannula_chain")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--presence-relative-fraction", type=float, default=0.05)
    parser.add_argument("--cannula-precision-recall-beta", type=float, default=0.25)
    args = parser.parse_args()

    recipe = PipelineRecipeV2(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
        roma_representation="binary", dice_class_weights=DICE_CLASS_WEIGHTS_10TO1,
        cannula_tool_only_method="keypoint_ray_then_pca_boundary",
        presence_relative_fraction=args.presence_relative_fraction,
        cannula_precision_recall_beta=args.cannula_precision_recall_beta,
    )
    pipeline = build_registration_pipeline_v2(recipe)
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v2_pipeline_binary_dice10to1_cannula_chain", "device": args.device,
            "roma_representation": recipe.roma_representation, "dice_class_weights": recipe.dice_class_weights,
            "cannula_tool_only_method": recipe.cannula_tool_only_method,
            "recipe_fields": {
                "presence_relative_fraction": recipe.presence_relative_fraction,
                "keep_largest_component": recipe.keep_largest_component,
                "remove_endoilluminator": recipe.remove_endoilluminator,
                "cannula_precision_recall_beta": recipe.cannula_precision_recall_beta,
            },
        },
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(json_safe({k: v for k, v in summary.items() if k not in ("scenario_summary", "branch_summary")}))
    print("branch_summary:", json_safe(summary.get("branch_summary", {})))


if __name__ == "__main__":
    main()
