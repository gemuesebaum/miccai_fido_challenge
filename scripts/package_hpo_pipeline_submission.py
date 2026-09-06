#!/usr/bin/env python3
"""Package a FIDO Task-2 submission ZIP from the pipeline_hpo_fixed_01 HPO run.

Two named configs (see notebooks/32_pipeline_hpo_analysis.ipynb for how they
were picked, and notebooks/25_modular_mask_provider_pipeline.ipynb for the
same values wired into the adaptive registration pipeline for interactive
testing):
  best_trial    -- single best trial (#25, mean_auc=0.7998).
  top10_median  -- elementwise median of the top 10 trials' 9 parameters --
                   a robustness hedge, since the top 10 are statistically
                   indistinguishable given per-trial seed noise.

Builds one ZIP per requested config via FidoSubmissionPreparer (adaptive
registration enabled, dice/crop/threshold knobs set from the chosen config),
then runs the official evaluator against it unless --build-only is passed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from fido_pipeline.deployment import FidoSubmissionPreparer, FourSpecialistSubmission, SpecialistRun

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "outputs/remote/training"

# Same 4 runs as notebooks/25_modular_mask_provider_pipeline.ipynb's recipe.
# oct_tools is "..._tool_extent": hierarchy_redesign_01__oct_tools_no_ilm_convnext
# was trained with enface_model_variant=high_resolution_tool_extent (see its
# run.json) -- the plain oct_high_resolution architecture would silently
# load the wrong model class.
FUNDUS_VESSELS = SpecialistRun(TRAIN / "hierarchy_redesign_01__cf_vessel_ilm_convnext", "fundus_high_resolution")
FUNDUS_TOOLS = SpecialistRun(TRAIN / "background_softmax_01__cf_tools_no_ilm_convnext", "fundus_high_resolution")
OCT_VESSELS = SpecialistRun(TRAIN / "hierarchy_redesign_01__oct_vessel_ilm_convnext", "oct_high_resolution")
OCT_TOOLS = SpecialistRun(TRAIN / "hierarchy_redesign_01__oct_tools_no_ilm_convnext", "oct_high_resolution_tool_extent")

HPO_CANDIDATES = {
    "best_trial": dict(
        dice_early_stopping_patience=34, dice_iterations=323,
        dice_learning_rate=0.27363063852838615, dice_regularization=1.9519798213854616e-05,
        ilm_threshold=0.6038764996698307, tool_guided_crop_size=640, tool_only_crop_size=192,
        tool_union_threshold=0.29250453474103616, vessel_threshold=0.44500147087535435,
    ),
    "top10_median": dict(
        dice_early_stopping_patience=39, dice_iterations=309,
        dice_learning_rate=0.13903493452401822, dice_regularization=1.7632204042217804e-05,
        ilm_threshold=0.5536460115560163, tool_guided_crop_size=640, tool_only_crop_size=192,
        tool_union_threshold=0.2895899794826002, vessel_threshold=0.4852797594134868,
    ),
}


def build(config_name: str, *, torch_hub: Path, output_dir: Path) -> Path:
    hpo = HPO_CANDIDATES[config_name]
    specification = FourSpecialistSubmission(
        fundus_vessels=FUNDUS_VESSELS, fundus_tools=FUNDUS_TOOLS,
        oct_vessels=OCT_VESSELS, oct_tools=OCT_TOOLS,
        threshold={"vessels": hpo["vessel_threshold"], "ilm": hpo["ilm_threshold"]},
        tool_union_threshold=hpo["tool_union_threshold"],
        adaptive_registration={
            "enabled": True,
            "minimum_vessel_pixels": 100, "minimum_tool_pixels": 200, "tool_discovery_dilation_px": 50,
            "tool_guided_crop_size": hpo["tool_guided_crop_size"],
            "tool_only_crop_size": hpo["tool_only_crop_size"],
            "dice_learning_rate": hpo["dice_learning_rate"],
            "dice_iterations": hpo["dice_iterations"],
            "dice_regularization": hpo["dice_regularization"],
            "dice_early_stopping_patience": hpo["dice_early_stopping_patience"],
            "verbose": False,
        },
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"pipeline_hpo_fixed_01__{config_name}.zip"
    output = FidoSubmissionPreparer(ROOT).prepare(specification, destination=destination, torch_hub=torch_hub)
    print(f"[{config_name}] built {output} ({output.stat().st_size / 2**30:.2f} GiB)")
    return output


def test(zip_path: Path, *, cases: int, scenario: str | None) -> None:
    arguments = [
        sys.executable, str(ROOT / "scripts/test_fido_submission.py"),
        "--submission", str(zip_path),
        "--data", str(ROOT / "data/raw"),
        "--official-repository", str(ROOT / "external/fido"),
        "--cases", str(cases),
    ]
    if scenario:
        arguments += ["--scenario", scenario]
    subprocess.run(arguments, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=(*HPO_CANDIDATES, "both"), default="both")
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--torch-hub", type=Path, default=ROOT / "weights/torch/hub")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/submission")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    names = tuple(HPO_CANDIDATES) if args.config == "both" else (args.config,)
    for name in names:
        zip_path = build(name, torch_hub=args.torch_hub, output_dir=args.output_dir)
        if not args.build_only:
            test(zip_path, cases=args.cases, scenario=args.scenario)


if __name__ == "__main__":
    main()
