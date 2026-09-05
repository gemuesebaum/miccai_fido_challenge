#!/usr/bin/env python3
"""Stratified HPO for the production ensemble registration pipeline.

Segmentation is the expensive, parameter-independent part of every trial, so
it is run exactly once per selected case and cached (point ``--cache-dir`` at
job-local SSD -- see ``scripts/remote/run_fido_pipeline_hpo.slurm``); Optuna
then only re-runs mask thresholding + registration + Dice refinement per
trial, over the 9 approved knobs (``ProductionPipelineHPO.search_space()``).
Trial 0 is pinned to the current production baseline
(``ProductionPipelineHPO.BASELINE``) so every run starts with a sanity check.

The cohort is 5 error quintiles (ranked on a completed control benchmark's
``cases.jsonl``, e.g. a ``ChallengePipelineBenchmarkRunner`` run of the
current production ensemble) x per-scenario balance within each quintile --
see ``ErrorQuintileScenarioSampler``.

Usage:
    python scripts/run_pipeline_hpo.py \\
        --fundus-vessels <3 split dirs> --fundus-tools <3 split dirs> \\
        --oct-vessels <3 split dirs> --oct-tools <3 split dirs> \\
        --benchmark-cases outputs/pipeline_benchmarks/<control_run>/cases.jsonl \\
        --cache-dir /local/nvme/$USER_$SLURM_JOB_ID/probability_cache \\
        --output outputs/pipeline_hpo/<run_id> --trials 80
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections

from fido_pipeline.benchmarking import (
    EnsembleProbabilityCache, ErrorQuintileScenarioSampler, ProductionPipelineHPO,
)
from fido_pipeline.deployment import SegmenterEnsembleSpec, SegmenterSpec, default_fido_pipeline_recipe


def ensemble(paths: list[Path], checkpoint: str, threshold: float) -> SegmenterEnsembleSpec:
    return SegmenterEnsembleSpec(tuple(
        SegmenterSpec(run=path, checkpoint=checkpoint, threshold=threshold) for path in paths
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"),
    )
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--fundus-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--fundus-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-vessels", type=Path, nargs="+", required=True)
    parser.add_argument("--oct-tools", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", choices=("best", "ema", "auto"), default="best")
    parser.add_argument(
        "--threshold", type=float, default=.5,
        help="Only affects SegmenterSpec's own .provide() path, which this HPO never calls "
        "(it reads predict_raw_probability() directly and thresholds itself per trial).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--benchmark-cases", type=Path, required=True,
        help="cases.jsonl from a completed ChallengePipelineBenchmarkRunner control run of "
        "the current production ensemble -- ranks cases into 5 error quintiles and balances "
        "scenarios within each.",
    )
    parser.add_argument("--per-quintile", type=int, default=15, help="10-20; cohort size = 5x this")
    parser.add_argument("--sample-seed", type=int, default=17)
    parser.add_argument(
        "--cache-dir", type=Path, required=True,
        help="Where to materialize the ensemble-probability cache. Point this at job-local "
        "SSD (e.g. /local/nvme/$USER_$SLURM_JOB_ID/probability_cache), NOT the network home "
        "directory: computed once per case here, then reused unchanged by every trial.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Permanent result directory.")
    parser.add_argument("--trials", type=int, default=80)
    parser.add_argument("--sampler-seed", type=int, default=17)
    parser.add_argument(
        "--repetition-seeds", nargs="+", type=int, default=(17, 29, 43),
        help="Each trial is evaluated once per seed and averaged -- RoMa's balanced "
        "correspondence sampling is stochastic, so a single pass can't tell a genuinely "
        "better configuration from one that just drew lucky correspondences.",
    )
    args = parser.parse_args()

    groups = {
        "fundus_vessel_ilm": args.fundus_vessels, "fundus_tools": args.fundus_tools,
        "oct_vessel_ilm": args.oct_vessels, "oct_tools": args.oct_tools,
    }
    for name, paths in groups.items():
        if len(paths) < 2:
            raise ValueError(f"{name} requires at least two ensemble members")

    recipe = default_fido_pipeline_recipe(
        "production_pipeline_hpo",
        cf_vessel_ilm=ensemble(args.fundus_vessels, args.checkpoint, args.threshold),
        cf_tools=ensemble(args.fundus_tools, args.checkpoint, args.threshold),
        oct_vessel_ilm=ensemble(args.oct_vessels, args.checkpoint, args.threshold),
        oct_tools=ensemble(args.oct_tools, args.checkpoint, args.threshold),
        roma_repository=args.roma_repository, device=args.device,
        postprocessing="object_consistency", keep_largest_component=False,
    )
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)

    sampler = ErrorQuintileScenarioSampler(args.benchmark_cases, seed=args.sample_seed)
    case_ids, cohort_metadata = sampler.select(per_quintile=args.per_quintile)
    print(json.dumps({"cohort": cohort_metadata}, indent=2), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(cohort_metadata, indent=2) + "\n")

    probability_cache = EnsembleProbabilityCache(pipeline, dataset, args.cache_dir)
    cases = probability_cache.materialize(case_ids)

    hpo = ProductionPipelineHPO(
        cases, output=args.output, roma_repository=args.roma_repository,
        device=args.device, seed=args.sampler_seed, cohort_metadata=cohort_metadata,
        repetitions=tuple(args.repetition_seeds),
    )
    result = hpo.run(trials=args.trials)
    print("Best value (mean AUC):", result["best_value"])
    print("Best parameters:", json.dumps(result["best_parameters"], indent=2))


if __name__ == "__main__":
    main()
