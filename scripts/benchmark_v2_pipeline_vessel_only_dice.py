#!/usr/bin/env python3
"""Same as ``benchmark_v2_pipeline.py``, except every ``ClassAwareDiceRefiner``
used by v2's branches has its ``class_weights`` replaced with a
VESSELS-ONLY weighting: ILM and every tool class (forceps, endoilluminator,
cannula) get weight 0, vessels gets weight 1. A class simply left OUT of
``class_weights`` does NOT mean "ignored" -- ``ClassAwareDiceRefiner.refine``
defaults any unlisted active class to weight 1.0 (``self.class_weights.get(name, 1.0)``)
-- so this explicitly zeroes every non-vessel class rather than omitting them.

Only ``tool_guided_vessel``/``vessel_primary`` call a Dice refiner at all in
v2; ``tool_only``'s cannula keypoint-ray/PCA-boundary strategy and the
RoMa-similarity fallback never run Dice refinement and are unaffected by
this change.

Usage:
    python scripts/benchmark_v2_pipeline_vessel_only_dice.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections
from benchmark_v2_pipeline import V2ChallengePipelineBenchmarkRunner

from fido_pipeline.benchmarking import json_safe
from fido_pipeline.mask_registration.refinement import ClassAwareDiceRefiner
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2

VESSEL_ONLY_CLASS_WEIGHTS = {"vessels": 1.0, "ilm": 0.0, "forceps": 0.0, "endoilluminator": 0.0, "cannula": 0.0}


def swap_to_vessel_only_dice(pipeline) -> int:
    """Find every ``ClassAwareDiceRefiner`` reachable from v2's branches and
    replace its ``class_weights`` in place. Several branches can share the
    SAME refiner object (v1's own construction reuses one ``dice_refiner``
    across ``tool_guided_vessel``/``vessel_primary``), so this de-duplicates
    by object identity before patching. Returns how many distinct refiner
    objects were patched."""
    patched: dict[int, ClassAwareDiceRefiner] = {}
    for branch in pipeline.registration_pipeline.policy.branches:
        target = getattr(branch, "pipeline", None)
        recipe = getattr(target, "recipe", None)
        refiner = getattr(recipe, "refiner", None) if recipe is not None else None
        if isinstance(refiner, ClassAwareDiceRefiner):
            patched[id(refiner)] = refiner
    for refiner in patched.values():
        refiner.class_weights = dict(VESSEL_ONLY_CLASS_WEIGHTS)
    return len(patched)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_vessel_only_dice")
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
    patched = swap_to_vessel_only_dice(pipeline)
    print(f"Patched {patched} ClassAwareDiceRefiner instance(s) to vessels-only weighting", flush=True)
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v2_pipeline_vessel_only_dice", "device": args.device,
            "dice_class_weights": VESSEL_ONLY_CLASS_WEIGHTS,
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
