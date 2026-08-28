#!/usr/bin/env python3
"""Generate the native structural en-face report for one official FIDO case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fido_pipeline.data import FidoDataset
from fido_pipeline.enface import ProjectionBank
from fido_pipeline.visualization import plot_projection_bank, plot_runtime_breakdown, plot_volume_slices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing Task 2, or Task 2 itself")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/enface"))
    parser.add_argument("--strict-shapes", action="store_true")
    args = parser.parse_args()

    dataset = FidoDataset(args.data, strict_shapes=args.strict_shapes)
    case = dataset[args.index]
    results = ProjectionBank().generate(case)
    destination = args.output / case.case_id
    destination.mkdir(parents=True, exist_ok=True)

    for result in results:
        np.save(destination / f"{result.method}.npy", result.image)
    figures = {
        "projection_bank.png": plot_projection_bank(results, reference=case.microscope_image, columns=3),
        "volume_slices.png": plot_volume_slices(case.oct_volume),
        "runtime.png": plot_runtime_breakdown({result.method: result.runtime_ms for result in results}),
    }
    for filename, figure in figures.items():
        figure.savefig(destination / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)

    report = {
        "dataset_cases": len(dataset),
        "case_id": case.case_id,
        "oct_shape": list(case.oct_volume.shape),
        "oct_dtype": str(case.oct_volume.dtype),
        "microscope_shape": list(case.microscope_image.shape),
        "ground_truth": None if case.ground_truth is None else case.ground_truth.tolist(),
        "projections": [
            {"method": result.method, "runtime_ms": result.runtime_ms, **result.diagnostics}
            for result in results
        ],
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Loaded {case.case_id}: OCT {case.oct_volume.shape}, microscope {case.microscope_image.shape}")
    print(f"Wrote en-face report to {destination.resolve()}")


if __name__ == "__main__":
    main()
