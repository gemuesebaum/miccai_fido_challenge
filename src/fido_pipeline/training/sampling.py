"""Presence-aware sampling for sparse multilabel segmentation classes."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def presence_balanced_sampler(
    dataset, indices, *, maximum_weight: float = 5.0,
    rarity_power: float = 0.5, seed: int = 0,
) -> WeightedRandomSampler:
    """Oversample cases containing rare classes without changing epoch length."""
    indices = list(map(int, indices))
    if not indices:
        raise ValueError("cannot sample an empty training split")
    presence = np.stack([
        np.asarray(dataset[index]["target"]).reshape(
            np.asarray(dataset[index]["target"]).shape[0], -1
        ).any(axis=1)
        for index in indices
    ])
    prevalence = presence.mean(axis=0)
    rarity = np.power(1.0 / np.maximum(prevalence, 1 / len(indices)), rarity_power)
    rarity /= max(float(rarity.min()), 1e-8)
    weights = np.ones(len(indices), dtype=np.float64)
    for row, active in enumerate(presence):
        if active.any():
            weights[row] = min(float(rarity[active].max()), maximum_weight)
    generator = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), num_samples=len(indices),
        replacement=True, generator=generator,
    )
