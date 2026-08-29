"""Convert semantic tensors into image-like matcher inputs."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from .baseclass import MaskRepresentationBuilder
from .models import ImagePair, MaskPair


def _resize_channels(array: np.ndarray, shape: tuple[int, int] | None, interpolation: int) -> np.ndarray:
    if shape is None or array.shape[1:] == shape:
        return array
    height, width = shape
    return np.stack([
        cv2.resize(channel, (width, height), interpolation=interpolation)
        for channel in array
    ])


class BinaryUnionRepresentation(MaskRepresentationBuilder):
    def __init__(
        self,
        *,
        threshold: float = 0.5,
        moving_shape: tuple[int, int] | None = (512, 512),
        soft: bool = False,
    ) -> None:
        self.threshold = float(threshold)
        self.moving_shape = moving_shape
        self.soft = bool(soft)

    def build(self, pair: MaskPair) -> ImagePair:
        indices = pair.active_class_indices
        fixed = np.max(pair.fixed[list(indices)], axis=0)
        moving = np.max(pair.moving[list(indices)], axis=0)
        if not self.soft:
            fixed = (fixed >= self.threshold).astype(np.float32)
            moving = (moving >= self.threshold).astype(np.float32)
        moving = _resize_channels(moving[None], self.moving_shape, cv2.INTER_LINEAR if self.soft else cv2.INTER_NEAREST)[0]
        return ImagePair(self._rgb(fixed), self._rgb(moving))

    @staticmethod
    def _rgb(image) -> np.ndarray:
        return np.repeat(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)


class SemanticColorRepresentation(MaskRepresentationBuilder):
    DEFAULT_COLORS = {
        "vessels": (0, 255, 255),
        "ilm": (255, 255, 0),
        "forceps": (255, 0, 0),
        "endoilluminator": (0, 255, 0),
        "cannula": (0, 0, 255),
    }

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        moving_shape: tuple[int, int] | None = (512, 512),
        soft: bool = False,
        colors: Mapping[str, tuple[int, int, int]] | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.moving_shape = moving_shape
        self.soft = bool(soft)
        self.colors = dict(self.DEFAULT_COLORS if colors is None else colors)

    def build(self, pair: MaskPair) -> ImagePair:
        moving = _resize_channels(
            pair.moving, self.moving_shape, cv2.INTER_LINEAR if self.soft else cv2.INTER_NEAREST
        )
        return ImagePair(self._render(pair.fixed, pair), self._render(moving, pair))

    def _render(self, probabilities, pair) -> np.ndarray:
        canvas = np.zeros((*probabilities.shape[1:], 3), dtype=np.float32)
        for index in pair.active_class_indices:
            confidence = probabilities[index]
            alpha = confidence if self.soft else (confidence >= self.threshold).astype(np.float32)
            color = np.asarray(self.colors.get(pair.class_names[index], (255, 255, 255)), dtype=np.float32)
            canvas = np.maximum(canvas, alpha[..., None] * color)
        return np.ascontiguousarray(np.round(canvas).astype(np.uint8))
