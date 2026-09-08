"""Adapters for mask-aware projective refinement."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from fido_pipeline.registration import (
    ClassAwareDiceHomographyRefiner, RegistrationResult, SimilarityDiceHomographyRefiner,
    SimilarityPSOBounds, SimilarityPSOHomographyRefiner,
)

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
        max_corner_offset_px: float | None = None,
        score_mode: str = "dice",
        precision_recall_beta: float = 0.5,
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
            max_corner_offset_px=max_corner_offset_px,
            score_mode=score_mode,
            precision_recall_beta=precision_recall_beta,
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


class SimilarityDiceRefiner(MaskHomographyRefiner):
    """Mask-Dice refinement restricted to a similarity transform (rotation +
    uniform scale + translation, 4 DOF) -- see
    ``SimilarityDiceHomographyRefiner`` for why. Use in place of
    ``ClassAwareDiceRefiner`` whenever the initial fit is already a trusted
    similarity transform (e.g. from ``SimilarityHomographyEstimator``) that
    should only be polished, not reshaped into a general homography.
    """

    def __init__(
        self,
        *,
        moving_shape: tuple[int, int] = (512, 512),
        class_weights: Mapping[str, float] | None = None,
        iterations: int = 150,
        learning_rate: float = 0.05,
        optimization_shape: tuple[int, int] = (256, 256),
        device: str | None = None,
        regularization: float = 1e-4,
        early_stopping_patience: int | None = 30,
        max_corner_offset_px: float | None = None,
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
            max_corner_offset_px=max_corner_offset_px,
        )

    def refine(self, pair: MaskPair, initial: RegistrationResult) -> RegistrationResult:
        moving = np.stack([
            cv2.resize(channel, self.moving_shape[::-1], interpolation=cv2.INTER_LINEAR)
            for channel in pair.moving
        ])
        indices = pair.active_class_indices
        weights = tuple(self.class_weights.get(pair.class_names[index], 1.0) for index in indices)
        refiner = SimilarityDiceHomographyRefiner(
            class_indices=indices, class_weights=weights, **self.settings
        )
        result = refiner.refine(initial, pair.fixed, moving)
        result.method = f"{initial.method}_then_{result.method}"
        result.diagnostics["active_class_names"] = tuple(pair.class_names[index] for index in indices)
        return result


class SimilarityPSORefiner(MaskHomographyRefiner):
    """Mask-Dice refinement over a similarity transform via GPU-parallel PSO
    rather than gradient descent -- see ``SimilarityPSOHomographyRefiner``.

    Use in place of ``SimilarityDiceRefiner`` when the initial fit's error
    can span a wide, non-convex range (e.g. a discrete rotation-flip
    ambiguity) that Adam can't reliably escape; use ``SimilarityDiceRefiner``
    instead for local polish of an already-close initial fit, since PSO with
    a wide swarm is far more expensive per call.
    """

    def __init__(
        self,
        *,
        bounds: SimilarityPSOBounds,
        moving_shape: tuple[int, int] = (512, 512),
        class_weights: Mapping[str, float] | None = None,
        swarm_size: int = 512,
        max_iters: int = 150,
        n_swarms: int = 1,
        c1: float = 1.5,
        c2: float = 1.5,
        inertia: float = 0.6,
        velocity_clamp_fraction: float | None = 0.5,
        optimization_shape: tuple[int, int] = (256, 256),
        device: str | None = None,
        early_stopping: bool = True,
        early_stopping_patience: int = 25,
        random_seed: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.moving_shape = moving_shape
        self.class_weights = dict(class_weights or {})
        self.settings = dict(
            bounds=bounds,
            swarm_size=swarm_size,
            max_iters=max_iters,
            n_swarms=n_swarms,
            c1=c1,
            c2=c2,
            inertia=inertia,
            velocity_clamp_fraction=velocity_clamp_fraction,
            optimization_shape=optimization_shape,
            device=device,
            early_stopping=early_stopping,
            early_stopping_patience=early_stopping_patience,
            random_seed=random_seed,
            verbose=verbose,
        )

    def refine(self, pair: MaskPair, initial: RegistrationResult) -> RegistrationResult:
        moving = np.stack([
            cv2.resize(channel, self.moving_shape[::-1], interpolation=cv2.INTER_LINEAR)
            for channel in pair.moving
        ])
        indices = pair.active_class_indices
        weights = tuple(self.class_weights.get(pair.class_names[index], 1.0) for index in indices)
        refiner = SimilarityPSOHomographyRefiner(
            class_indices=indices, class_weights=weights, **self.settings
        )
        result = refiner.refine(initial, pair.fixed, moving)
        result.method = f"{initial.method}_then_{result.method}"
        result.diagnostics["active_class_names"] = tuple(pair.class_names[index] for index in indices)
        return result
