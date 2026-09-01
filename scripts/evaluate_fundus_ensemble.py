#!/usr/bin/env python3
"""Evaluate individual and ensemble fundus checkpoints on a shared test split."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.training.ensemble_evaluation import FundusEnsembleEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--no-tune-postprocessing", action="store_true")
    args = parser.parse_args()
    FundusEnsembleEvaluator(
        args.runs, args.raw, args.output, device=args.device, split=args.split,
        tune_object_dilation=not args.no_tune_postprocessing,
    ).evaluate()


if __name__ == "__main__":
    main()
