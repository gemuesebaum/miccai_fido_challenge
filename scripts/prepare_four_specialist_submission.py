#!/usr/bin/env python3
"""Build one offline challenge ZIP from four trained specialist run folders."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.deployment import (
    FidoSubmissionPreparer, FourSpecialistSubmission, SpecialistRun,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fundus-vessels", type=Path, required=True)
    parser.add_argument("--fundus-tools", type=Path, required=True)
    parser.add_argument("--oct-vessels", type=Path, required=True)
    parser.add_argument("--oct-tools", type=Path, required=True)
    # Defaults match the old 2-model-per-modality (vessels-only / 4-class
    # tools+ilm) runs. The hierarchy_redesign_01 tools_no_ilm runs need the
    # matching "*_tool_extent" architecture, and an nnU-Net-backed run needs
    # "fundus_nnunet_v2"/"oct_nnunet_v2" (or "..._tool_extent" for tools) --
    # see SubmissionPipelineFactory.ARCHITECTURES for the full set of keys.
    parser.add_argument("--fundus-vessels-architecture", default="fundus_high_resolution")
    parser.add_argument("--fundus-tools-architecture", default="fundus_high_resolution")
    parser.add_argument("--oct-vessels-architecture", default="oct_high_resolution")
    parser.add_argument("--oct-tools-architecture", default="oct_high_resolution")
    parser.add_argument("--checkpoint", default="best.pt", choices=("best.pt", "final_ema.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--torch-hub", type=Path, default=Path("weights/torch/hub"))
    parser.add_argument("--recipe", default="hpo_winner_auc06740")
    args = parser.parse_args()

    run = lambda path, architecture: SpecialistRun(path, architecture, args.checkpoint)
    specification = FourSpecialistSubmission(
        fundus_vessels=run(args.fundus_vessels, args.fundus_vessels_architecture),
        fundus_tools=run(args.fundus_tools, args.fundus_tools_architecture),
        oct_vessels=run(args.oct_vessels, args.oct_vessels_architecture),
        oct_tools=run(args.oct_tools, args.oct_tools_architecture),
        recipe=args.recipe,
    )
    output = FidoSubmissionPreparer(Path(__file__).resolve().parents[1]).prepare(
        specification, destination=args.output, torch_hub=args.torch_hub,
    )
    print(f"Validated offline submission: {output}")
    print(f"Archive size: {output.stat().st_size / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
