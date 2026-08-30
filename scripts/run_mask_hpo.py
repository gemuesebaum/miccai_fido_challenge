#!/usr/bin/env python3
"""Run resumable three-seed Optuna TPE for binary mask registration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.benchmarking import (
    MaskRegistrationHPO, segmented_benchmark_case, select_case_ids,
)
from fido_pipeline.data import SegmentedFidoDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fido_data"))
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling-reference", type=Path, required=True)
    parser.add_argument("--sampling-reference-recipe", default="binary_union_dice")
    parser.add_argument("--sample-size", type=int, default=150)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--repetition-seeds", nargs="+", type=int, default=(17, 29, 43))
    parser.add_argument("--sampler-seed", type=int, default=2026)
    parser.add_argument(
        "--trials", type=int, default=100,
        help="Number of additional trials to append to the resumable study.",
    )
    parser.add_argument("--timeout-hours", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--study-name", default="binary_union_refinement_tpe")
    args = parser.parse_args()
    dataset = SegmentedFidoDataset(args.data)
    selection = select_case_ids(
        dataset.case_ids, size=args.sample_size, seed=args.sample_seed,
        reference_run=args.sampling_reference,
        reference_recipe=args.sampling_reference_recipe,
    )
    cases = tuple(
        segmented_benchmark_case(dataset.find(case_id)) for case_id in selection.case_ids
    )
    print(json.dumps({
        "cases": len(cases), "selection": selection.metadata,
        "repetition_seeds": args.repetition_seeds, "trials": args.trials,
    }, indent=2))
    study = MaskRegistrationHPO(
        cases,
        roma_repository=args.roma_repository,
        output_directory=args.output,
        device=args.device,
        repetitions=tuple(args.repetition_seeds),
        sampler_seed=args.sampler_seed,
        study_name=args.study_name,
        selection_metadata=selection.metadata,
    ).optimize(
        trials=args.trials,
        timeout_seconds=None if args.timeout_hours is None else args.timeout_hours * 3600,
    )
    print("Best AUC:", study.best_value)
    print("Best parameters:", json.dumps(study.best_params, indent=2))


if __name__ == "__main__":
    main()
