"""Mask-pair preprocessing stages."""

from __future__ import annotations

import numpy as np

from .baseclass import MaskPairProcessor
from .models import MaskPair


class MaskProcessorChain(MaskPairProcessor):
    def __init__(self, processors: list[MaskPairProcessor] | tuple[MaskPairProcessor, ...]) -> None:
        self.processors = tuple(processors)

    def process(self, pair: MaskPair) -> MaskPair:
        for processor in self.processors:
            pair = processor.process(pair)
        return pair


class PassThroughMaskPairProcessor(MaskPairProcessor):
    def process(self, pair: MaskPair) -> MaskPair:
        metadata = {**pair.metadata, "active_class_indices": tuple(range(len(pair.class_names)))}
        return pair.updated(metadata=metadata)


class SelectClassesProcessor(MaskPairProcessor):
    """Retain an explicit semantic class subset and zero all other channels."""

    def __init__(self, classes: tuple[str, ...] | list[str]) -> None:
        if not classes:
            raise ValueError("at least one semantic class must be selected")
        self.classes = tuple(classes)

    def process(self, pair: MaskPair) -> MaskPair:
        unknown = sorted(set(self.classes) - set(pair.class_names))
        if unknown:
            raise ValueError(f"unknown semantic classes: {unknown}")
        active = tuple(pair.class_names.index(name) for name in self.classes)
        fixed, moving = pair.fixed.copy(), pair.moving.copy()
        inactive = np.setdiff1d(np.arange(len(pair.class_names)), active)
        fixed[inactive] = 0
        moving[inactive] = 0
        return pair.updated(
            fixed=fixed,
            moving=moving,
            metadata={**pair.metadata, "active_class_indices": active, "selected_classes": self.classes},
        )


class BilateralClassPresenceProcessor(MaskPairProcessor):
    """Zero a semantic class in both masks unless it is present in both."""

    def __init__(self, *, threshold: float = 0.5, minimum_foreground_pixels: int = 25) -> None:
        if not 0 <= threshold <= 1 or minimum_foreground_pixels <= 0:
            raise ValueError("invalid presence threshold or minimum pixel count")
        self.threshold = float(threshold)
        self.minimum_foreground_pixels = int(minimum_foreground_pixels)

    def process(self, pair: MaskPair) -> MaskPair:
        fixed_counts = (pair.fixed >= self.threshold).sum(axis=(1, 2)).astype(int)
        moving_counts = (pair.moving >= self.threshold).sum(axis=(1, 2)).astype(int)
        eligible = np.zeros(len(pair.class_names), dtype=bool)
        eligible[list(pair.active_class_indices)] = True
        active = np.flatnonzero(
            eligible
            &
            (fixed_counts >= self.minimum_foreground_pixels)
            & (moving_counts >= self.minimum_foreground_pixels)
        )
        if not len(active):
            raise ValueError("no semantic class is sufficiently present in both masks")
        fixed, moving = pair.fixed.copy(), pair.moving.copy()
        inactive = np.setdiff1d(np.arange(len(pair.class_names)), active)
        fixed[inactive] = 0
        moving[inactive] = 0
        presence = {
            name: {
                "fixed_pixels": int(fixed_counts[index]),
                "moving_pixels": int(moving_counts[index]),
                "retained": bool(index in active),
            }
            for index, name in enumerate(pair.class_names)
        }
        retained_names = tuple(pair.class_names[index] for index in active)
        retained_tools = tuple(
            name for name in retained_names
            if name in {"forceps", "endoilluminator", "cannula"}
        )
        vessels_retained = "vessels" in retained_names
        if vessels_retained and retained_tools:
            evidence_path = "vessels_and_tools"
        elif vessels_retained:
            evidence_path = "vessels_only"
        elif retained_tools:
            evidence_path = "tools_only"
        else:
            evidence_path = "other_shared_classes_only"
        metadata = {
            **pair.metadata,
            "active_class_indices": tuple(map(int, active)),
            "bilateral_class_presence": presence,
            "bilateral_threshold": self.threshold,
            "bilateral_minimum_foreground_pixels": self.minimum_foreground_pixels,
            "evidence_path": evidence_path,
            "retained_class_names": retained_names,
            "identified_shared_tools": retained_tools,
            "evidence_decision": (
                f"Using {', '.join(retained_names)} for RoMa; path={evidence_path}."
            ),
        }
        return pair.updated(fixed=fixed, moving=moving, metadata=metadata)
