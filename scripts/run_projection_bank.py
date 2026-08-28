#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fido_pipeline.data import load_case
from fido_pipeline.enface import ProjectionBank
from fido_pipeline.visualization import plot_projection_bank, plot_volume_slices


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate structural en-face projections for one FIDO pair")
    parser.add_argument("--oct", type=Path, required=True)
    parser.add_argument("--fundus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--npz-key")
    args = parser.parse_args()

    case = load_case(args.oct, args.fundus, case_id=args.case_id, npz_key=args.npz_key)
    results = ProjectionBank().generate(case)
    args.output.mkdir(parents=True, exist_ok=True)
    for result in results:
        np.save(args.output / f"{result.method}.npy", result.image)

    figure = plot_projection_bank(results, reference=case.microscope_image)
    figure.savefig(args.output / "projection_bank.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    figure = plot_volume_slices(case.oct_volume)
    figure.savefig(args.output / "volume_slices.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    report = {
        "case_id": case.case_id,
        "oct_shape": list(case.oct_volume.shape),
        "fundus_shape": list(case.microscope_image.shape),
        "projections": [
            {"method": item.method, "runtime_ms": item.runtime_ms, **item.diagnostics}
            for item in results
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote projection report to {args.output.resolve()}")


if __name__ == "__main__":
    main()

