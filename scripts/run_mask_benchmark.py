#!/usr/bin/env python3
"""Run named mask-registration recipes locally or on a GPU server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.benchmarking import (
    JsonlBenchmarkRecorder,
    RecipeBenchmarkRunner,
    RecipeRegistry,
    select_case_ids,
    segmented_benchmark_case,
)
from fido_pipeline.data import SegmentedFidoDataset
from fido_pipeline.evaluation import FidoHomographyEvaluator


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fido_data"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recipes", nargs="+", default=None,
        help="Named recipes. By default all coarse registry recipes are run.",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu, or a torch device")
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Deterministic screening subset size; omit for the complete dataset.",
    )
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--sampling-reference", type=Path, default=None,
        help="Prior run directory/cases.jsonl used to retain easy, borderline, and failed cases.",
    )
    parser.add_argument("--sampling-reference-recipe", default="binary_union_dice")
    parser.add_argument("--max-cases", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--progress-interval", type=int, default=50,
        help="Print one rolling performance line every N evaluated case-recipes; 0 disables it.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-recipes", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    registry = RecipeRegistry()
    if args.list_recipes:
        for name in registry.names:
            spec = registry.specification(name)
            print(f"{name:36s} [{spec.tier}] {spec.description}")
        return
    names = tuple(args.recipes or registry.names)
    dataset = SegmentedFidoDataset(args.data)
    sample_size = args.sample_size if args.sample_size is not None else args.max_cases
    selection = select_case_ids(
        dataset.case_ids,
        size=sample_size,
        seed=args.sample_seed,
        reference_run=args.sampling_reference,
        reference_recipe=args.sampling_reference_recipe,
    )
    cases = [segmented_benchmark_case(dataset.find(case_id)) for case_id in selection.case_ids]
    print(
        f"Selection: {selection.metadata['method']} | "
        f"{selection.metadata['selected_size']}/{len(dataset)} cases"
    )
    pipelines = registry.build_many(
        names, roma_repository=args.roma_repository, device=args.device
    )
    with JsonlBenchmarkRecorder(
        args.output, overwrite=args.overwrite, resume=args.resume
    ) as recorder:
        summary = RecipeBenchmarkRunner(
            pipelines,
            evaluator=FidoHomographyEvaluator(
                maximum_auc_threshold_px=20, pass_thresholds=(10, 20)
            ),
            recorder=recorder,
            progress_interval=args.progress_interval,
            run_metadata=selection.metadata,
        ).run(cases)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
