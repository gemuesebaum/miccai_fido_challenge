#!/usr/bin/env python3
"""Benchmark four probability-mean specialist ensembles through the full pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner
from fido_pipeline.deployment import (
    SegmenterEnsembleSpec, SegmenterSpec, default_fido_pipeline_recipe,
)
from benchmark_final_pipeline import (
    ProjectionCacheFidoDataset, use_precomputed_oct_projections,
)
from fido_pipeline.mask_registration import (
    MaskRegistrationPipeline, NoRefinement, SimilarityDiceRefiner,
)
from fido_pipeline.registration import SimilarityHomographyEstimator


def ensemble(paths: list[Path], checkpoint: str, threshold: float) -> SegmenterEnsembleSpec:
    return SegmenterEnsembleSpec(tuple(
        SegmenterSpec(run=path, checkpoint=checkpoint, threshold=threshold)
        for path in paths
    ))


def apply_registration_ablation(recipe, *, transform: str, refinement: str) -> None:
    """Modify every branch consistently while preserving shared pipelines."""
    branch_names = (
        "multi_tool_paired_vessel", "multi_tool_paired",
        "multi_tool_ambiguous_vessel", "multi_tool_ambiguous",
        "tool_guided_vessel", "vessel_primary", "tool_ilm_guided",
        "tool_only", "generic_tool_fallback",
    )
    replacements = {}
    for name in branch_names:
        branch = getattr(recipe, name)
        old_pipeline = branch.pipeline
        if id(old_pipeline) in replacements:
            branch.pipeline = replacements[id(old_pipeline)]
            continue
        old = old_pipeline.recipe
        estimator = old.homography_estimator
        if transform == "similarity":
            estimator = SimilarityHomographyEstimator(
                reprojection_threshold=estimator.reprojection_threshold,
                confidence=estimator.confidence,
                max_iterations=estimator.max_iterations,
            )
        refiner = old.refiner
        if refinement == "none":
            refiner = NoRefinement()
        elif transform == "similarity" and not isinstance(refiner, NoRefinement):
            settings = dict(refiner.settings)
            settings.pop("squareness_weight", None)
            refiner = SimilarityDiceRefiner(
                moving_shape=refiner.moving_shape,
                class_weights=refiner.class_weights,
                **settings,
            )
        new_pipeline = MaskRegistrationPipeline(replace(
            old, homography_estimator=estimator, refiner=refiner,
            name=f"{old.name}__{transform}__{refinement}",
        ))
        replacements[id(old_pipeline)] = new_pipeline
        branch.pipeline = new_pipeline
    if refinement == "none":
        recipe.refine_tool_only = "never"
        recipe.follow_up_refiner = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--fundus-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--fundus-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument(
        "--projection-cache", type=Path,
        default=Path("data/processed/oct_projections_mean_std_max"),
    )
    parser.add_argument("--checkpoint", choices=("best", "ema", "auto"), default="best")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="production_probability_mean_ensemble")
    parser.add_argument("--transform", choices=("homography", "similarity"), default="homography")
    parser.add_argument("--refinement", choices=("dice", "none"), default="dice")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    groups = {
        "fundus_vessel_ilm": args.fundus_vessels,
        "fundus_tools": args.fundus_tools,
        "oct_vessel_ilm": args.oct_vessels,
        "oct_tools": args.oct_tools,
    }
    for name, paths in groups.items():
        if len(paths) < 2:
            raise ValueError(f"{name} requires at least two ensemble members")

    recipe = default_fido_pipeline_recipe(
        args.name,
        cf_vessel_ilm=ensemble(args.fundus_vessels, args.checkpoint, args.threshold),
        cf_tools=ensemble(args.fundus_tools, args.checkpoint, args.threshold),
        oct_vessel_ilm=ensemble(args.oct_vessels, args.checkpoint, args.threshold),
        oct_tools=ensemble(args.oct_tools, args.checkpoint, args.threshold),
        roma_repository=args.roma_repository, device=args.device,
        postprocessing="object_consistency", keep_largest_component=False,
    )
    apply_registration_ablation(
        recipe, transform=args.transform, refinement=args.refinement,
    )
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    summary = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output,
        name=args.name, resume=not args.no_resume,
        progress_interval=args.progress_interval,
        metadata={
            "ensemble_members": {
                name: [str(path.resolve()) for path in paths]
                for name, paths in groups.items()
            },
            "fusion": "arithmetic_mean_probability",
            "threshold": args.threshold,
            "checkpoint": args.checkpoint,
            "registration": "default_adaptive_pipeline",
            "transform": args.transform,
            "refinement": args.refinement,
            "oct_source": "precomputed_mean_std_max_projection_cache",
        },
        dataset=dataset,
    ).run()
    print(f"Summary: {args.output / 'summary.json'}")
    print(f"Sortable cases: {args.output / 'cases.csv'}")
    print(f"Detailed failures: {args.output / 'failures.json'}")
    return summary


if __name__ == "__main__":
    main()
