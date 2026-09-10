#!/usr/bin/env python3
"""Full-dataset benchmark of the UNMODIFIED v1 pipeline
(``production_pipeline_recipe`` -- the exact 9-branch decision tree,
``object_consistency`` postprocessing, ``keep_largest_component=False``,
``production_ensemble_01`` checkpoints), for a fair, apples-to-apples
comparison against ``benchmark_v2_pipeline.py`` on the SAME checkpoints.

This is NOT ``benchmark_final_pipeline.py`` -- that script hardcodes an
OLDER, DIFFERENT recipe (``hierarchy_redesign_01`` single-model checkpoints,
different Dice class weights/reprojection threshold/RoMa settings) that
predates the tuning ``production_pipeline_recipe`` and
``fido_task2_v4.zip`` both actually ship. Comparing v2 against THAT would
confound registration-logic differences with segmentation-checkpoint/
hyperparameter differences. This script isolates the registration logic
alone: same checkpoints, same Dice weights, same RoMa/crop/threshold
settings as v2 reuses verbatim for ``tool_guided_vessel``/``vessel_primary``
-- the only thing that differs from v2 is the absence of v2's new
preprocessing chain (endoilluminator handling, unified object consistency
with keep_largest_component, per-class bilateral presence threshold) and
the 9-branch (not 4-branch) decision tree.

Usage:
    python scripts/benchmark_v1_production_ensemble.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner
from fido_pipeline.deployment import production_pipeline_recipe


def use_precomputed_oct_projections(pipeline) -> None:
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_mask_provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", default="v1_production_ensemble_full")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    args = parser.parse_args()

    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    recipe = production_pipeline_recipe(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
    )
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v1_production_ensemble (production_pipeline_recipe, unmodified)",
            "device": args.device,
            "postprocessing": recipe.postprocessing, "keep_largest_component": recipe.keep_largest_component,
            "tool_union_threshold": recipe.tool_union_threshold,
        },
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(summary)


if __name__ == "__main__":
    main()
