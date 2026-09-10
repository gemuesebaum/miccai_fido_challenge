#!/usr/bin/env python3
"""Same as ``benchmark_v1_production_ensemble.py`` (v1, ``production_ensemble_01``
checkpoints, unmodified 9-branch decision tree), except every branch's RoMa
correspondence provider is switched from ``SemanticColorRepresentation``
(each class rendered in its own fixed color) to ``BinaryUnionRepresentation``
(every active class unioned into one plain binary foreground mask, no
per-class color/identity at all).

``SemanticEndpointEvidenceFilter`` still enforces same-class endpoints from
the ORIGINAL per-class probability tensors (``pair.fixed``/``active_class_indices``),
never from the rendered image -- so this change affects only what RoMa
itself sees when matching, not the downstream same-class filtering.

Usage:
    python scripts/benchmark_v1_production_ensemble_binary_mask.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/pipeline_benchmarks/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner
from fido_pipeline.deployment import production_pipeline_recipe
from fido_pipeline.mask_registration import BinaryUnionRepresentation


def use_precomputed_oct_projections(pipeline) -> None:
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_mask_provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def swap_to_binary_representation(recipe, *, threshold: float = 0.5, moving_shape=(512, 512)) -> int:
    """Replace every branch's correspondence-provider representation with a
    fresh ``BinaryUnionRepresentation`` -- in place, on the SAME provider
    objects several branches share (e.g. tool_only/generic_tool_fallback),
    so patching once covers every branch that references it. Returns how
    many distinct provider objects were patched, for a sanity print."""
    branches = (
        recipe.multi_tool_paired_vessel, recipe.multi_tool_paired,
        recipe.multi_tool_ambiguous_vessel, recipe.multi_tool_ambiguous,
        recipe.tool_guided_vessel, recipe.vessel_primary,
        recipe.tool_ilm_guided, recipe.tool_only, recipe.generic_tool_fallback,
    )
    patched: dict[int, object] = {}
    for branch in branches:
        provider = branch.pipeline.recipe.correspondence_provider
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
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", default="v1_production_ensemble_binary_mask")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    args = parser.parse_args()

    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    recipe = production_pipeline_recipe(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
    )
    patched_count = swap_to_binary_representation(recipe)
    print(f"Patched {patched_count} distinct correspondence-provider representations to BinaryUnionRepresentation", flush=True)
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    runner = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output, name=args.name,
        resume=not args.no_resume, progress_interval=args.progress_interval,
        metadata={
            "recipe": "v1_production_ensemble (BinaryUnionRepresentation instead of SemanticColorRepresentation)",
            "device": args.device, "representation": "binary_union",
        },
        dataset=dataset,
    )
    summary = runner.run(case_ids=args.case_ids)
    print(summary)


if __name__ == "__main__":
    main()
