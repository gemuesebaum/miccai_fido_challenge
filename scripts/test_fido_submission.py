#!/usr/bin/env python3
"""Run the official FIDO ingestion/scoring on one scenario or all scenarios."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def load_module(path: Path, name: str):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class OfficialTask2LocalTester:
    def __init__(self, *, official_repository: Path, data_root: Path) -> None:
        self.bundle = official_repository / "Codabench Bundle"
        candidate = data_root / "Task 2"
        self.data = candidate if candidate.is_dir() else data_root

    def run(self, submission: Path, *, scenario: str | None = None) -> dict:
        ingestion = load_module(
            self.bundle / "ingestion_program" / "ingestion_registration.py",
            "fido_official_ingestion_registration",
        )
        scoring = load_module(
            self.bundle / "scoring_program" / "scoring_registration.py",
            "fido_official_scoring_registration",
        )
        ingestion.CHALLENGE_DATA_DIR = self.data
        scoring.CHALLENGE_DATA_DIR = self.data
        # Dependencies belong in the pre-created environment during development.
        ingestion.install_requirements = lambda _: None
        if scenario:
            scenario_dir = self._scenario_directory(scenario)
            ingestion.scenario_dirs = lambda: [scenario_dir]
            ingestion.NUM_EVAL_CASES = 10**9
        with tempfile.TemporaryDirectory(prefix="fido_submission_test_") as temporary:
            root = Path(temporary)
            predictions, scores = root / "predictions", root / "scores"
            predictions.mkdir(); scores.mkdir()
            self._call_main(ingestion, predictions, submission)
            self._call_main(scoring, predictions, scores)
            result = json.loads((scores / "scores.json").read_text())
            durations = json.loads((predictions / "durations.json").read_text())
            result["durations"] = durations
            return result

    def _scenario_directory(self, scenario: str) -> Path:
        direct = self.data / scenario
        if direct.is_dir():
            return direct
        matches = [path for path in self.data.iterdir() if path.is_dir() and path.name.lower() == scenario.lower()]
        if not matches:
            raise FileNotFoundError(f"scenario not found below {self.data}: {scenario}")
        return matches[0]

    @staticmethod
    def _call_main(module, *arguments):
        previous = sys.argv
        sys.argv = [str(module.__file__), *(str(value) for value in arguments)]
        try:
            module.main()
        finally:
            sys.argv = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=Path("submission"))
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--official-repository", type=Path, default=Path("external/fido"))
    parser.add_argument("--scenario", help="For example Scenario_01; omit to use official all-scenario selection")
    args = parser.parse_args()
    result = OfficialTask2LocalTester(
        official_repository=args.official_repository,
        data_root=args.data,
    ).run(args.submission, scenario=args.scenario)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
