"""Adapters for mask-aware projective refinement."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from fido_pipeline.registration import ClassAwareDiceHomographyRefiner, RegistrationResult

from .baseclass import MaskHomographyRefiner
from .models import MaskPair


class NoRefinement(MaskHomographyRefiner):
    def refine(self, pair: MaskPair, initial: RegistrationResult) -> RegistrationResult:
        return initial


class ClassAwareDiceRefiner(MaskHomographyRefiner):
    def __init__(
        self,
        *,
        moving_shape: tuple[int, int] = (512, 512),
        class_weights: Mapping[str, float] | None = None,
        iterations: int = 150,
        learning_rate: float = 1.0,
        optimization_shape: tuple[int, int] = (256, 256),
        device: str | None = None,
        regularization: float = 1e-5,
        early_stopping_patience: int | None = 30,
        squareness_weight: float = 0.0,
    ) -> None:
        self.moving_shape = moving_shape
        self.class_weights = dict(class_weights or {})
        self.settings = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            optimization_shape=optimization_shape,
            device=device,
            regularization=regularization,
            early_stopping_patience=early_stopping_patience,
            squareness_weight=squareness_weight,
        )

    def refine(self, pair: MaskPair, initial: RegistrationResult) -> RegistrationResult:
        moving = np.stack([
            cv2.resize(channel, self.moving_shape[::-1], interpolation=cv2.INTER_LINEAR)
            for channel in pair.moving
        ])
        indices = pair.active_class_indices
        weights = tuple(self.class_weights.get(pair.class_names[index], 1.0) for index in indices)
        refiner = ClassAwareDiceHomographyRefiner(
            class_indices=indices, class_weights=weights, **self.settings
        )
        result = refiner.refine(initial, pair.fixed, moving)
        result.method = f"{initial.method}_then_{result.method}"
        result.diagnostics["active_class_names"] = tuple(pair.class_names[index] for index in indices)
        return result
