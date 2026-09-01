#!/usr/bin/env python3
"""Render the focused ensemble decision report from an existing evaluation JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.training import FundusEnsembleEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.evaluation.parent
    result = json.loads(args.evaluation.read_text(encoding="utf-8"))
    report = FundusEnsembleEvaluator.render_decision_report(result, output)
    print(json.dumps(report, indent=2))
    print(f"No-TTA figure: {output / 'decision_no_tta_individual_vs_ensemble.png'}")
    print(f"Flip4 figure: {output / 'decision_flip4_individual_vs_ensemble.png'}")


if __name__ == "__main__":
    main()
