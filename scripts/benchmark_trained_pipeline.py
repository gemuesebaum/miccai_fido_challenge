#!/usr/bin/env python3
"""Benchmark four trained specialists through the complete current pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.benchmarking import ChallengePipelineBenchmarkRunner
from fido_pipeline.deployment import SubmissionBundleBuilder, SubmissionPipelineFactory
from fido_pipeline.mask_registration import (
    RegistrationEvidenceAnalyzer, RuleBasedMaskRegistrationPipeline,
    VesselFirstRegistrationPolicy,
)


def checkpoint(run: Path, requested: str) -> Path:
    candidates = (run / requested, run / "best.pt", run / "final.pt", run / "final_ema.pt")
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no usable checkpoint below {run}: {[path.name for path in candidates]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--fundus-vessels", type=Path, required=True)
    parser.add_argument("--fundus-tools", type=Path, required=True)
    parser.add_argument("--oct-vessels", type=Path, required=True)
    parser.add_argument("--oct-tools", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--recipe", default="hpo_winner_auc06740")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="control_specialists_adaptive")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--plain-recipe", action="store_true", help="Disable vessel-first adaptive policy")
    parser.add_argument("--minimum-vessel-pixels", type=int, default=100)
    parser.add_argument("--minimum-tool-pixels", type=int, default=200)
    parser.add_argument("--tool-discovery-dilation-px", type=int, default=50)
    parser.add_argument("--tool-guided-crop", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--tool-only-crop", type=int, nargs=2, default=(256, 256))
    args = parser.parse_args()

    runs = {
        "fundus_vessels": args.fundus_vessels,
        "fundus_tools": args.fundus_tools,
        "oct_vessels": args.oct_vessels,
        "oct_tools": args.oct_tools,
    }
    checkpoints = {name: checkpoint(path, args.checkpoint) for name, path in runs.items()}
    configuration = {
        "registration_recipe": args.recipe,
        "oct_class_mapping": {
            "vessels": "vessels", "ilm": "ilm", "forceps": "forceps",
            "endoilluminator": "endoilluminator", "cannula": "cannula",
        },
    }
    bundle = (
        SubmissionBundleBuilder(configuration=configuration)
        .add_fundus(checkpoints["fundus_vessels"], architecture="fundus_high_resolution")
        .add_fundus(checkpoints["fundus_tools"], architecture="fundus_high_resolution")
        .add_oct(checkpoints["oct_vessels"], architecture="oct_high_resolution")
        .add_oct(checkpoints["oct_tools"], architecture="oct_high_resolution")
        .build()
    )
    pipeline = SubmissionPipelineFactory(
        roma_repository=args.roma_repository, device=args.device,
    ).from_bundle(bundle)
    adaptive_configuration = {
        "enabled": not args.plain_recipe,
        "minimum_vessel_pixels": args.minimum_vessel_pixels,
        "minimum_tool_pixels": args.minimum_tool_pixels,
        "tool_discovery_dilation_px": args.tool_discovery_dilation_px,
        "tool_guided_crop_shape": list(args.tool_guided_crop),
        "tool_only_crop_shape": list(args.tool_only_crop),
    }
    if not args.plain_recipe:
        pipeline.registration_pipeline = RuleBasedMaskRegistrationPipeline(
            pipeline.registration_pipeline,
            evidence_analyzer=RegistrationEvidenceAnalyzer(
                minimum_vessel_pixels=args.minimum_vessel_pixels,
                minimum_tool_pixels=args.minimum_tool_pixels,
                tool_discovery_dilation_px=args.tool_discovery_dilation_px,
            ),
            policy=VesselFirstRegistrationPolicy(),
            tool_guided_crop_shape=tuple(args.tool_guided_crop),
            tool_only_crop_shape=tuple(args.tool_only_crop),
            verbose=False,
        )
    summary = ChallengePipelineBenchmarkRunner(
        pipeline, raw_root=args.raw, output_directory=args.output,
        name=args.name, resume=not args.no_resume,
        progress_interval=args.progress_interval,
        metadata={
            "run_directories": {name: str(path.resolve()) for name, path in runs.items()},
            "checkpoints": {name: str(path.resolve()) for name, path in checkpoints.items()},
            "architectures": {
                "fundus_vessels": "fundus_high_resolution",
                "fundus_tools": "fundus_high_resolution",
                "oct_vessels": "oct_high_resolution",
                "oct_tools": "oct_high_resolution",
            },
            "registration_recipe": args.recipe,
            "adaptive_registration": adaptive_configuration,
            "selection": "all available Task-2 cases",
        },
    ).run()
    print(f"Summary: {args.output / 'summary.json'}")
    print(f"Sortable cases: {args.output / 'cases.csv'}")
    print(f"Detailed failures: {args.output / 'failures.json'}")
    return summary


if __name__ == "__main__":
    main()
