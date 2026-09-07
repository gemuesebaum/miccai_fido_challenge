#!/usr/bin/env python3
"""TPE-based HPO for the cannula keypoint-ray registration pipeline
(``fido_pipeline.keypoint_registration``), plus an optional Arm C baseline
comparison against the current production ``tool_only`` branch (CF
heuristic tip-crop -> RoMa v2 -> similarity fit) run with STANDARD
settings on the SAME cannula-only cases -- "we ran HPO on the pipeline
once it completely failed", so Arm C intentionally never gets tuned here.

Both arms are evaluated on one shared, stratified (proportional to each
scenario's own cannula-only population -- see ``CannulaCohortSampler``)
sample of cannula-only cases (cannula present, forceps absent, GT tip in
both CF/OCT) drawn from every scenario that has any, not just one.

Segmentation + keypoint extraction are the expensive, HPO-parameter-
independent parts of every trial for the keypoint-ray pipeline, so they
run exactly once per sampled case and are cached to disk
(``PrecomputedCaseCache``, point ``--precompute-cache-dir`` at local SSD);
each of the up-to-``--trials`` Optuna trials then only re-runs the cheap
tip-definition -> ray-estimation -> registration -> gradient-refinement ->
evaluation chain. Resuming against the same ``--output`` (same
``study.sqlite3``) tops up to the same trial target instead of
restarting.

Usage (HPO only):
    python scripts/cannula_registration_hpo.py \\
        --raw data/raw --train-root outputs/remote/training \\
        --keypoints data/processed/tool_keypoints_v1/tool_keypoints.jsonl \\
        --precompute-cache-dir /local/nvme/$USER/cannula_precompute_cache \\
        --output outputs/cannula_registration_hpo/<run_id> --trials 300

Usage (HPO + Arm C tool_only baseline, same cohort):
    python scripts/cannula_registration_hpo.py \\
        --raw data/raw --train-root outputs/remote/training \\
        --keypoints data/processed/tool_keypoints_v1/tool_keypoints.jsonl \\
        --precompute-cache-dir /local/nvme/$USER/cannula_precompute_cache \\
        --output outputs/cannula_registration_hpo/<run_id> --trials 300 \\
        --run-baseline \\
        --fundus-vessels <3 split dirs> --fundus-tools <3 split dirs> \\
        --oct-vessels <3 split dirs> --oct-tools <3 split dirs> \\
        --projection-cache data/processed/oct_projections_mean_std_max \\
        --probability-cache-dir /local/nvme/$USER/probability_cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.benchmarking import CannulaCohortSampler, CannulaToolOnlyBaseline
from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.keypoint_registration import CannulaRegistrationHPO, PrecomputedCaseCache
from fido_pipeline.keypoint_registration import cannula


def _use_precomputed_oct_projections(pipeline) -> None:
    """Swap the cannula OCT ``EnsembleToolSegmenter``'s underlying
    specialist(s) to consume an already-projected (3,H,W) mean/std/max
    bank instead of a raw OCT volume -- same swap
    ``benchmark_final_pipeline.use_precomputed_oct_projections`` applies to
    ``FidoRegistrationPipeline.oct_mask_provider``, just retargeted at
    ``EnsembleToolSegmenter.provider`` (an identical ``CompositeMaskProvider``/
    ``SemanticMaskProvider`` object, built by the same
    ``SubmissionPipelineFactory``). Needed because raw OCT volumes are
    pruned on remote once their projections are cached (see
    ``scripts/cache_oct_projections_and_prune.py``) -- without this, every
    case whose raw volume is gone raises "has no OCT volume" the moment
    ``FidoDataset.load`` runs, which is exactly what happened the first
    time this ran unpatched on the cluster.
    """
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    provider = pipeline.oct_segmenter.provider
    specialists = provider.providers if isinstance(provider, CompositeMaskProvider) else (provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)


def _run_hpo(args, case_ids: tuple[str, ...]) -> dict:
    from benchmark_final_pipeline import ProjectionCacheFidoDataset

    pipeline = cannula.build_pipeline(
        train_root=args.train_root, roma_repository=args.roma_repository, provider_device=args.device,
        evaluate_against_ground_truth=True,
    )
    _use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    precomputed_cases = PrecomputedCaseCache(pipeline, dataset, args.precompute_cache_dir).materialize(case_ids)

    hpo = CannulaRegistrationHPO(
        cases=precomputed_cases, pipeline=pipeline, output=args.output, seed=args.sampler_seed,
        cohort_metadata=args.cohort_metadata,
    )
    result = hpo.run(trials=args.trials)
    print("[HPO] best value (mean AUC):", result["best_value"])
    print("[HPO] best parameters:", json.dumps(result["best_parameters"], indent=2))
    return result


def _run_baseline(args, case_ids: tuple[str, ...]) -> dict:
    # Lazy imports: these pull in the full production ensemble/RoMa stack,
    # only needed at all when --run-baseline is passed.
    from benchmark_final_pipeline import ProjectionCacheFidoDataset, use_precomputed_oct_projections

    from fido_pipeline.benchmarking import EnsembleProbabilityCache
    from fido_pipeline.deployment import SegmenterEnsembleSpec, SegmenterSpec, default_fido_pipeline_recipe

    def ensemble(paths: list[Path]) -> SegmenterEnsembleSpec:
        return SegmenterEnsembleSpec(tuple(
            SegmenterSpec(run=path, checkpoint=args.checkpoint, threshold=args.threshold) for path in paths
        ))

    recipe = default_fido_pipeline_recipe(
        "cannula_tool_only_baseline",
        cf_vessel_ilm=ensemble(args.fundus_vessels), cf_tools=ensemble(args.fundus_tools),
        oct_vessel_ilm=ensemble(args.oct_vessels), oct_tools=ensemble(args.oct_tools),
        roma_repository=args.roma_repository, device=args.device,
    )
    # recipe.tool_only is the SAME ToolOnlyBranch default_fido_pipeline_recipe
    # wires into production -- every knob (crop size, RoMa setting, filters,
    # SimilarityHomographyEstimator) left at its shipped default, deliberately
    # never HPO'd here.
    pipeline = recipe.build_pipeline()
    use_precomputed_oct_projections(pipeline)
    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)

    probability_cache = EnsembleProbabilityCache(pipeline, dataset, args.probability_cache_dir)
    cached_cases = probability_cache.materialize(case_ids)

    baseline = CannulaToolOnlyBaseline(
        tool_only_branch=recipe.tool_only, output=args.output,
        evaluator=FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20)),
    )
    result = baseline.run(cached_cases)
    print("[BASELINE] tool_only mean AUC:", result["mean_auc"], "| success_rate:", result["success_rate"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
    )
    parser.add_argument("--train-root", type=Path, required=True, help="cannula CF/OCT keypoint model checkpoints root")
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cohort-size", type=int, default=50)
    parser.add_argument("--cohort-seed", type=int, default=17)
    parser.add_argument(
        "--precompute-cache-dir", type=Path, required=True,
        help="Where to materialize the segmentation+keypoint precompute cache. Point this at "
        "local SSD, NOT the network home directory -- computed once per case, then reused "
        "unchanged by every one of --trials HPO trials.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Permanent result directory.")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--sampler-seed", type=int, default=17)

    parser.add_argument(
        "--run-baseline", action="store_true",
        help="Also run Arm C (production tool_only branch, standard settings) on the same cohort.",
    )
    parser.add_argument("--fundus-vessels", type=Path, nargs="+")
    parser.add_argument("--fundus-tools", type=Path, nargs="+")
    parser.add_argument("--oct-vessels", type=Path, nargs="+")
    parser.add_argument("--oct-tools", type=Path, nargs="+")
    parser.add_argument("--checkpoint", choices=("best", "ema", "auto"), default="best")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--probability-cache-dir", type=Path)
    args = parser.parse_args()

    if args.run_baseline:
        missing = [
            name for name in ("fundus_vessels", "fundus_tools", "oct_vessels", "oct_tools", "probability_cache_dir")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"--run-baseline requires: {', '.join('--' + name.replace('_', '-') for name in missing)}")

    case_ids, cohort_metadata = CannulaCohortSampler(args.keypoints, seed=args.cohort_seed).select(
        target_size=args.cohort_size,
    )
    args.cohort_metadata = cohort_metadata
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cohort.json").write_text(json.dumps(cohort_metadata, indent=2) + "\n")
    print(json.dumps({"cohort": cohort_metadata}, indent=2), flush=True)

    _run_hpo(args, case_ids)
    if args.run_baseline:
        _run_baseline(args, case_ids)


if __name__ == "__main__":
    main()
