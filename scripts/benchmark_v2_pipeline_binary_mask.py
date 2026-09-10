#!/usr/bin/env python3
"""Same as ``benchmark_v2_pipeline.py`` (v2, current preprocessing chain +
4-branch tree), except every RoMa correspondence provider is switched from
``SemanticColorRepresentation`` (per-class color) to ``BinaryUnionRepresentation``
(all active classes unioned into one plain binary foreground mask, no
per-class identity). The cannula keypoint-ray/PCA-boundary ``tool_only``
strategy never uses a representation/RoMa at all and is unaffected -- only
``tool_guided_vessel``, ``vessel_primary``, the RoMa-default ``tool_only``
fallback, and ``generic_fallback`` are patched.

Usage:
    python scripts/benchmark_v2_pipeline_binary_mask.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections
from benchmark_v2_pipeline import V2ChallengePipelineBenchmarkRunner

from fido_pipeline.benchmarking import json_safe
from fido_pipeline.mask_registration import BinaryUnionRepresentation
from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2


def swap_to_binary_representation(pipeline, *, threshold: float = 0.5, moving_shape=(512, 512)) -> int:
    """Same idea as the v1 script's helper, reached through v2's own object
    graph: ``tool_guided_vessel``/``vessel_primary``/``generic_fallback`` are
    plain ``RegistrationBranch``es wrapping a ``MaskRegistrationPipeline``
    (``branch.pipeline.recipe.correspondence_provider``); the RoMa-default
    ``tool_only`` strategy is reached via ``pipeline.tool_only_dispatch.default.pipeline``
    instead, since ``ToolOnlyBranchV2.pipeline`` is a ``ToolOnlyDispatchPipeline``,
    not a ``MaskRegistrationPipeline``, and therefore has no ``.recipe`` of
    its own."""
    patched: dict[int, object] = {}
    for branch in pipeline.registration_pipeline.policy.branches:
        target = getattr(branch, "pipeline", None)
        recipe = getattr(target, "recipe", None)
        provider = getattr(recipe, "correspondence_provider", None) if recipe is not None else None
        if provider is not None and hasattr(provider, "representation"):
            patched[id(provider)] = provider
    default_strategy_pipeline = pipeline.tool_only_dispatch.default.pipeline
    provider = default_strategy_pipeline.recipe.correspondence_provider
    if hasattr(provider, "representation"):
        patched[id(provider)] = provider
    for provider in patched.values():
        provider.representation = BinaryUnionRepresentation(
            threshold=threshold, moving_shape=moving_shape, soft=False,
        )
    return len(patched)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="v2_pipeline_binary_mask")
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
    patched_count = swap_to_binary_representation(pipeline)
    print(f"Patched {patched_count} distinct correspondence-provider representations to BinaryUnionRepresentation", flush=True)
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = V2ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={"recipe": "v2_pipeline_binary_mask", "device": args.device, "representation": "binary_union", "recipe_fields": {
            "presence_relative_fraction": recipe.presence_relative_fraction,
            "keep_largest_component": recipe.keep_largest_component,
            "remove_endoilluminator": recipe.remove_endoilluminator,
            "enable_cannula_keypoint_ray": recipe.enable_cannula_keypoint_ray,
            "cannula_precision_recall_beta": recipe.cannula_precision_recall_beta,
        }},
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(json_safe({k: v for k, v in summary.items() if k not in ("scenario_summary", "branch_summary")}))
    print("branch_summary:", json_safe(summary.get("branch_summary", {})))


if __name__ == "__main__":
    main()
