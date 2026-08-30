#!/usr/bin/env python3
"""Run the trained OCT en-face segmenter on one raw FIDO case."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fido_pipeline.data import FidoDataset
from fido_pipeline.training import OCTSegmentationInferenceEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--input-mode", default="all",
        choices=("all", "std_repeated", "mean_repeated", "p10_repeated"),
    )
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args()
    dataset = FidoDataset(args.raw)
    if args.case_id:
        matches = [reference for reference in dataset.references if reference.case_id == args.case_id]
        if not matches:
            raise KeyError(f"unknown raw case: {args.case_id}")
        case = dataset.load(matches[0])
    else:
        case = dataset[args.case_index]
    engine = OCTSegmentationInferenceEngine(
        args.checkpoint, device=args.device, input_mode=args.input_mode,
        cpu_threads=args.cpu_threads,
    )
    result = engine.predict(case)
    print(
        f"{case.case_id}: {result.probability.shape} in "
        f"{result.runtime_ms / 1000:.3f}s on {result.device}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output, probability=result.probability,
            native_probability=result.native_probability,
            class_names=np.asarray(result.class_names),
            projection_names=np.asarray(result.projection_names),
            runtime_ms=np.asarray(result.runtime_ms), case_id=np.asarray(case.case_id),
        )


if __name__ == "__main__":
    main()
