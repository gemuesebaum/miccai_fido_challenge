"""Streaming, restart-friendly benchmark result recording."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

import numpy as np


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class JsonlBenchmarkRecorder:
    def __init__(
        self,
        output_directory: str | Path,
        *,
        overwrite: bool = False,
        resume: bool = False,
    ) -> None:
        if overwrite and resume:
            raise ValueError("overwrite and resume are mutually exclusive")
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.path = self.output_directory / "cases.jsonl"
        if self.path.exists() and not (overwrite or resume):
            raise FileExistsError(f"benchmark record already exists: {self.path}")
        self.completed = self._read_completed() if resume else set()
        self.handle = self.path.open("a" if resume else "w", encoding="utf-8")

    def _read_completed(self) -> set[tuple[str, str]]:
        completed = set()
        if not self.path.exists():
            return completed
        with self.path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                completed.add((str(record["case_id"]), str(record["recipe"])))
        return completed

    def has(self, case_id: str, recipe: str) -> bool:
        return (str(case_id), str(recipe)) in self.completed

    def write(self, record: dict) -> None:
        self.handle.write(json.dumps(json_safe(record), sort_keys=True) + "\n")
        self.handle.flush()
        self.completed.add((str(record["case_id"]), str(record["recipe"])))

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
