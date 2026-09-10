#!/usr/bin/env python3
"""Same as ``benchmark_v2_pipeline_binary_mask_vessel_only_dice.py``
(``BinaryUnionRepresentation`` for every RoMa correspondence provider),
except the Dice ``class_weights`` are NOT vessel-only -- vessels get weight
10, every other active class (ILM, forceps, endoilluminator, cannula) gets
weight 1, so non-vessel evidence still contributes to the refinement
objective, just at a tenth the relative weight of vessels.

Usage:
    python scripts/benchmark_v2_pipeline_binary_mask_dice_10to1.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections
from benchmark_v2_pipeline import V2ChallengePipelineBenchmarkRunner
from benchmark_v2_pipeline_binary_mask import swap_to_binary_representation

from fido_pipeline.benchmarking import json_safe
from fido_pipeline.mask_registration.refinement import ClassAwareDiceRefiner
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2

DICE_CLASS_WEIGHTS_10TO1 = {"vessels": 10.0, "ilm": 1.0, "forceps": 1.0, "endoilluminator": 1.0, "cannula": 1.0}


def swap_dice_class_weights(pipeline, class_weights: dict) -> int:
    """Same de-duplicated patch pattern as ``swap_to_vessel_only_dice``, with
    caller-supplied weights instead of a fixed vessels-only preset."""
    patched: dict[int, ClassAwareDiceRefiner] = {}
    for branch in pipeline.registration_pipeline.policy.branches:
        target = getattr(branch, "pipeline", None)
        recipe = getattr(target, "recipe", None)
        refiner = getattr(recipe, "refiner", None) if recipe is not None else None
        if isinstance(refiner, ClassAwareDiceRefiner):
            patched[id(refiner)] = refiner
    for refiner in patched.values():
        refiner.class_weights = dict(class_weights)
    return len(patched)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_binary_mask_dice_10to1")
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
    dice_patched = swap_dice_class_weights(pipeline, DICE_CLASS_WEIGHTS_10TO1)
    print(
        f"Patched {representation_patched} representation(s) to BinaryUnionRepresentation, "
        f"{dice_patched} Dice refiner(s) to {DICE_CLASS_WEIGHTS_10TO1}", flush=True,
    )
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v2_pipeline_binary_mask_dice_10to1", "device": args.device,
            "representation": "binary_union", "dice_class_weights": DICE_CLASS_WEIGHTS_10TO1,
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
