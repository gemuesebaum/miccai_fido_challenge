#!/usr/bin/env python3
"""Combines both v2 ablations into one run: ``BinaryUnionRepresentation``
(instead of ``SemanticColorRepresentation``) for every RoMa correspondence
provider, AND a vessels-only ``class_weights`` (ILM/forceps/endoilluminator/
cannula all weight 0) for the shared ``ClassAwareDiceRefiner`` used by
``tool_guided_vessel``/``vessel_primary``. Cannula ``tool_only`` cases still
use the keypoint-ray strategy as usual (unaffected by either change -- it
never builds a representation or calls Dice refinement).

See ``benchmark_v2_pipeline_binary_mask.py`` and
``benchmark_v2_pipeline_vessel_only_dice.py`` for each ablation in isolation;
this script reuses their exact patch functions rather than duplicating them.

Usage:
    python scripts/benchmark_v2_pipeline_binary_mask_vessel_only_dice.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections
from benchmark_v2_pipeline import V2ChallengePipelineBenchmarkRunner
from benchmark_v2_pipeline_binary_mask import swap_to_binary_representation
from benchmark_v2_pipeline_vessel_only_dice import VESSEL_ONLY_CLASS_WEIGHTS, swap_to_vessel_only_dice

from fido_pipeline.benchmarking import json_safe
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_binary_mask_vessel_only_dice")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--enable-cannula-keypoint-ray", type=int, default=1)
    parser.add_argument("--presence-relative-fraction", type=float, default=0.05)
    parser.add_argument("--cannula-precision-recall-beta", type=float, default=0.25)
    args = parser.parse_args()

    recipe = PipelineRecipeV2(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
        enable_cannula_keypoint_ray=bool(args.enable_cannula_keypoint_ray),
        presence_relative_fraction=args.presence_relative_fraction,
        cannula_precision_recall_beta=args.cannula_precision_recall_beta,
    )
    pipeline = build_registration_pipeline_v2(recipe)
    representation_patched = swap_to_binary_representation(pipeline)
    dice_patched = swap_to_vessel_only_dice(pipeline)
    print(
        f"Patched {representation_patched} representation(s) to BinaryUnionRepresentation, "
        f"{dice_patched} Dice refiner(s) to vessels-only weighting", flush=True,
    )
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v2_pipeline_binary_mask_vessel_only_dice", "device": args.device,
            "representation": "binary_union", "dice_class_weights": VESSEL_ONLY_CLASS_WEIGHTS,
            "recipe_fields": {
                "presence_relative_fraction": recipe.presence_relative_fraction,
                "keep_largest_component": recipe.keep_largest_component,
                "remove_endoilluminator": recipe.remove_endoilluminator,
                "enable_cannula_keypoint_ray": recipe.enable_cannula_keypoint_ray,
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
