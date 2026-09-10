#!/usr/bin/env python3
"""Build an offline challenge ZIP from four three-member specialist ensembles."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.deployment import (
    FidoSubmissionPreparer, FourSpecialistSubmission, SpecialistRun,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--run-id", default="production_ensemble_01")
    parser.add_argument("--checkpoint", default="best.pt", choices=("best.pt", "final_ema.pt"))
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--split-count", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--torch-hub", type=Path, required=True)
    args = parser.parse_args()

    def members(modality: str, task: str, architecture: str):
        return tuple(
            SpecialistRun(
                args.training_root / f"{args.run_id}__{modality}_{task}_convnext__split{split}",
                architecture, args.checkpoint,
            )
            for split in range(args.split_count)
        )

    specification = FourSpecialistSubmission(
        fundus_vessels=members("cf", "vessel_ilm", "fundus_high_resolution"),
        fundus_tools=members(
            "cf", "tools_no_ilm", "fundus_high_resolution_tool_extent",
        ),
        oct_vessels=members("oct", "vessel_ilm", "oct_high_resolution"),
        oct_tools=members(
            "oct", "tools_no_ilm", "oct_high_resolution_tool_extent",
        ),
        threshold=args.threshold,
    )
    output = FidoSubmissionPreparer(Path(__file__).resolve().parents[1]).prepare(
        specification, destination=args.output, torch_hub=args.torch_hub,
    )
    print(f"Validated ensemble submission: {output}")
    print(f"Archive size: {output.stat().st_size / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
