#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fido_pipeline.data import FidoDataset
from fido_pipeline.enface import OfficialXOCTBackend, XOCTConfig, XOCTGenerator
from fido_pipeline.visualization import plot_image_grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XOCT on one official FIDO Task-2 case")
    parser.add_argument("data", type=Path, help="Directory containing Task 2, or Task 2 itself")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/xoct/3m/latest_net_G.pth"))
    parser.add_argument("--external", type=Path, default=Path("external/xoct"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--projection", choices=("mean", "max", "percentile"), default="mean")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/xoct"))
    args = parser.parse_args()

    case = FidoDataset(args.data)[args.index]
    backend = OfficialXOCTBackend(args.external, args.checkpoint, device=args.device)
    result = XOCTGenerator(backend, XOCTConfig(projection=args.projection)).generate(case)
    case_output = args.output / case.case_id
    case_output.mkdir(parents=True, exist_ok=True)
    np.save(case_output / f"{result.method}.npy", result.image)
    figure = plot_image_grid(
        [case.microscope_image, result.image],
        ["microscope", f"{result.method} · {result.runtime_ms:.1f} ms"],
        columns=2,
    )
    figure.savefig(case_output / f"{result.method}.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    report = {"case_id": case.case_id, "runtime_ms": result.runtime_ms, **result.diagnostics}
    (case_output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote XOCT result to {case_output.resolve()}")


if __name__ == "__main__":
    main()

