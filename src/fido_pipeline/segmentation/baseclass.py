"""Contracts only; segmentation algorithms intentionally belong to a later iteration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class RepresentationResult:
    image: NDArray[np.float32]
    kind: str
    runtime_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RepresentationGenerator(ABC):
    @abstractmethod
    def generate(self, image: NDArray[np.generic]) -> RepresentationResult:
        """Create a matching representation such as a soft vessel map."""

