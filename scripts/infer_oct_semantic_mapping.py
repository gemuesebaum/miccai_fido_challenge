#!/usr/bin/env python3
"""Infer scenario-specific semantic mappings for native OCT integer labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.training.oct_semantic_mapping import (
    OCTSemanticMappingConfiguration, OCTSemanticMappingEstimator,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-containment", type=float, default=.35)
    parser.add_argument("--minimum-margin", type=float, default=.10)
    parser.add_argument("--minimum-winner-agreement", type=float, default=.60)
    parser.add_argument("--minimum-frames", type=int, default=3)
    parser.add_argument("--cf-dilation-px", type=int, default=0)
    parser.add_argument("--progress-interval", type=int, default=50)
    args = parser.parse_args()
    configuration = OCTSemanticMappingConfiguration(
        minimum_containment=args.minimum_containment,
        minimum_margin=args.minimum_margin,
        minimum_winner_agreement=args.minimum_winner_agreement,
        minimum_frames=args.minimum_frames,
        cf_dilation_px=args.cf_dilation_px,
    )
    estimator = OCTSemanticMappingEstimator(args.raw, configuration)
    result = estimator.estimate(progress_interval=args.progress_interval)
    path = estimator.save(result, args.output)
    mapped = sum(
        row["status"] == "mapped"
        for scenario in result["scenario_mappings"].values()
        for row in scenario.values()
    )
    total = sum(len(scenario) for scenario in result["scenario_mappings"].values())
    print(f"Saved {mapped}/{total} accepted mappings to {path}", flush=True)


if __name__ == "__main__":
    main()
