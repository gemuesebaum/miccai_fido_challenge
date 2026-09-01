#!/usr/bin/env python3
"""Create a root-correct FIDO Task-2 ZIP from the inference-only runtime."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path


class FidoSubmissionPackager:
    def __init__(self, project_root: Path) -> None:
        self.root = project_root.resolve()

    def package(self, *, model: Path, destination: Path) -> Path:
        model = model.resolve()
        if not model.is_file():
            raise FileNotFoundError(f"submission model not found: {model}")
        roma = self.root / "external" / "romav2"
        if not (roma / "src" / "romav2").is_dir():
            raise FileNotFoundError(f"RoMaV2 checkout not found: {roma}")
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fido_package_") as temporary:
            stage = Path(temporary)
            shutil.copy2(self.root / "submission" / "inference.py", stage / "inference.py")
            shutil.copy2(self.root / "submission" / "requirements.txt", stage / "requirements.txt")
            shutil.copy2(model, stage / "model_1.pth")
            shutil.copytree(
                self.root / "src" / "fido_pipeline", stage / "src" / "fido_pipeline",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copytree(
                roma, stage / "external" / "romav2",
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "tests", "benchmarks"),
            )
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage))
        self.validate(destination)
        return destination

    @staticmethod
    def validate(path: Path) -> None:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
        missing = {"inference.py", "model_1.pth"} - names
        if missing:
            raise RuntimeError(f"invalid submission archive; missing root files: {sorted(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("submission/model_1.pth"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission/fido_task2.zip"))
    args = parser.parse_args()
    destination = FidoSubmissionPackager(Path(__file__).resolve().parents[1]).package(
        model=args.model, destination=args.output,
    )
    print(f"Submission ZIP: {destination}")


if __name__ == "__main__":
    main()
