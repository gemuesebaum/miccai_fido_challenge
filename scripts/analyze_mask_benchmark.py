#!/usr/bin/env python3
"""Print and optionally save summaries for one mask-registration run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fido_pipeline.benchmarking import BenchmarkRunAnalyzer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analyzer = BenchmarkRunAnalyzer(args.run)
    summaries = analyzer.summaries()
    print(json.dumps(summaries, indent=2))
    if args.output:
        analyzer.write_summary(args.output)


if __name__ == "__main__":
    main()
