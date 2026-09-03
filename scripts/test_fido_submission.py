#!/usr/bin/env python3
"""Run the official FIDO ingestion/scoring on one scenario or all scenarios."""

from __future__ import annotations

import argparse
import importlib.util
import json
import stat
import sys
import tempfile
import zipfile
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

    def run(
        self, submission: Path, *, scenario: str | None = None,
        maximum_cases: int | None = None,
    ) -> dict:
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
        if maximum_cases is not None:
            if maximum_cases < 1:
                raise ValueError("maximum_cases must be positive")
            ingestion.NUM_EVAL_CASES = int(maximum_cases)
        if scenario:
            scenario_dir = self._scenario_directory(scenario)
            ingestion.scenario_dirs = lambda: [scenario_dir]
        is_zip = Path(submission).is_file() and Path(submission).suffix.lower() == ".zip"
        with tempfile.TemporaryDirectory(prefix="fido_submission_test_") as temporary:
            root = Path(temporary)
            submission_dir = self._materialize_submission(submission, root / "submission")
            if is_zip:
                # Codabench extracts the submission into /app/ingested_program and
                # mounts it read-only. Mirror that so a submission that tries to
                # write into its own directory (e.g. a torch hub cache) fails here
                # instead of surfacing only on the real official run.
                self._lock_readonly(submission_dir)
            predictions, scores = root / "predictions", root / "scores"
            predictions.mkdir(); scores.mkdir()
            try:
                selected = ingestion.selected_cases()
                if not selected:
                    raise RuntimeError("official ingestion selected no cases")
                raw_oct = ingestion.load_oct_volume(*selected[0])
                if raw_oct is None or raw_oct.ndim != 3:
                    raise RuntimeError("submission smoke test requires a raw 3D OCT volume")
                print(
                    f"Official ingestion input check: raw OCT {raw_oct.shape}, "
                    f"dtype={raw_oct.dtype}; cases={len(selected)}",
                    flush=True,
                )
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                except ImportError:
                    torch = None
                self._call_main(ingestion, predictions, submission_dir)
                self._call_main(scoring, predictions, scores)
                result = json.loads((scores / "scores.json").read_text())
                durations = json.loads((predictions / "durations.json").read_text())
                result["durations"] = durations
                result["peak_cuda_memory_gib"] = (
                    float(torch.cuda.max_memory_allocated() / 2**30)
                    if torch is not None and torch.cuda.is_available() else None
                )
                return result
            finally:
                if is_zip:
                    self._unlock_writable(submission_dir)

    @staticmethod
    def _materialize_submission(submission: Path, destination: Path) -> Path:
        submission = Path(submission).resolve()
        if submission.is_dir():
            return submission
        if not submission.is_file() or submission.suffix.lower() != ".zip":
            raise FileNotFoundError(f"submission directory or ZIP not found: {submission}")
        destination.mkdir(parents=True)
        with zipfile.ZipFile(submission) as archive:
            destination_root = destination.resolve()
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if destination_root not in target.parents and target != destination_root:
                    raise ValueError(f"unsafe ZIP member: {member.filename}")
            archive.extractall(destination)
        return destination

    @staticmethod
    def _lock_readonly(root: Path) -> None:
        file_mode = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        dir_mode = file_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        for path in sorted(root.rglob("*"), reverse=True):
            path.chmod(dir_mode if path.is_dir() else file_mode)
        root.chmod(dir_mode)

    @staticmethod
    def _unlock_writable(root: Path) -> None:
        dir_mode = stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        root.chmod(dir_mode)
        for path in sorted(root.rglob("*")):
            path.chmod(dir_mode if path.is_dir() else (stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH))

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
    parser.add_argument("--cases", type=int, default=3, help="Number of official deterministic cases")
    parser.add_argument("--strict", action="store_true", help="Fail unless the Codabench contract passes")
    args = parser.parse_args()
    result = OfficialTask2LocalTester(
        official_repository=args.official_repository,
        data_root=args.data,
    ).run(args.submission, scenario=args.scenario, maximum_cases=args.cases)
    print(json.dumps(result, indent=2))
    if args.strict:
        problems = []
        if result.get("error"):
            problems.append(str(result["error"]))
        if int(result.get("num_cases", 0)) != args.cases:
            problems.append(f"expected {args.cases} scored cases, got {result.get('num_cases')}")
        if int(result.get("timed_out", 0)):
            problems.append(f"{result['timed_out']} cases exceeded 20 seconds")
        if int(result.get("cuda_available", 0)) != 1:
            problems.append("CUDA was unavailable")
        peak = result.get("peak_cuda_memory_gib")
        if peak is not None and peak >= 24:
            problems.append(f"peak CUDA allocation {peak:.2f} GiB exceeds challenge limit")
        if problems:
            raise RuntimeError("official submission validation failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()
