from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Iterator


@dataclass(slots=True)
class RuntimeRecord:
    name: str
    elapsed_ms: float = 0.0


@contextmanager
def measure(name: str) -> Iterator[RuntimeRecord]:
    record = RuntimeRecord(name)
    started = perf_counter()
    try:
        yield record
    finally:
        record.elapsed_ms = (perf_counter() - started) * 1000

