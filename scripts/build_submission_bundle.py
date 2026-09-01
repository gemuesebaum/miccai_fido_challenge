#!/usr/bin/env python3
"""Combine trained checkpoints into the required portable model_1.pth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.deployment import SubmissionBundleBuilder


def model_argument(value: str):
    try:
        architecture, path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use ARCHITECTURE=CHECKPOINT") from error
    return architecture, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fundus", action="append", type=model_argument, required=True)
    parser.add_argument("--oct", action="append", type=model_argument, required=True)
    parser.add_argument("--output", type=Path, default=Path("submission/model_1.pth"))
    parser.add_argument("--recipe", default="hpo_winner_auc06740")
    parser.add_argument(
        "--oct-class-map", type=Path,
        help="Optional JSON object mapping native OCT class names to canonical classes",
    )
    args = parser.parse_args()
    configuration = {"registration_recipe": args.recipe}
    if args.oct_class_map:
        configuration["oct_class_mapping"] = json.loads(args.oct_class_map.read_text())
    builder = SubmissionBundleBuilder(configuration=configuration)
    for architecture, checkpoint in args.fundus:
        builder.add_fundus(checkpoint, architecture=architecture)
    for architecture, checkpoint in args.oct:
        builder.add_oct(checkpoint, architecture=architecture)
    destination = builder.save(args.output)
    print(f"Submission model bundle: {destination.resolve()}")


if __name__ == "__main__":
    main()
