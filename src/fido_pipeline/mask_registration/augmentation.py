"""Geometric test-time augmentation with exact coordinate bookkeeping."""

from __future__ import annotations

import cv2
import numpy as np

from .baseclass import TestTimeAugmentation
from .models import AugmentedImagePair, ImagePair


class NoAugmentation(TestTimeAugmentation):
    def generate(self, images: ImagePair):
        identity = np.eye(3, dtype=np.float64)
        return (AugmentedImagePair("identity", images, identity, identity),)


class GeometricTestTimeAugmentation(TestTimeAugmentation):
    """Generate moving-image rotation and optional flip hypotheses."""

    def __init__(
        self,
        *,
        rotations_degrees: tuple[float, ...] = (0, 90, 180, 270),
        include_horizontal_flip: bool = False,
        include_vertical_flip: bool = False,
        interpolation: int = cv2.INTER_NEAREST,
    ) -> None:
        if not rotations_degrees or not np.isfinite(rotations_degrees).all():
            raise ValueError("rotations_degrees must contain finite values")
        self.rotations = tuple(dict.fromkeys(float(value) % 360 for value in rotations_degrees))
        self.horizontal = bool(include_horizontal_flip)
        self.vertical = bool(include_vertical_flip)
        self.interpolation = int(interpolation)

    def generate(self, images: ImagePair):
        moving = np.asarray(images.moving)
        height, width = moving.shape[:2]
        center = ((width - 1) / 2, (height - 1) / 2)
        flip_modes = [(False, False)]
        if self.horizontal:
            flip_modes.append((True, False))
        if self.vertical:
            flip_modes.append((False, True))
        if self.horizontal and self.vertical:
            flip_modes.append((True, True))
        hypotheses = []
        for angle in self.rotations:
            affine = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotation = np.vstack((affine, [0, 0, 1])).astype(np.float64)
            for horizontal, vertical in flip_modes:
                flip = np.eye(3, dtype=np.float64)
                if horizontal:
                    flip = np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], float) @ flip
                if vertical:
                    flip = np.array([[1, 0, 0], [0, -1, height - 1], [0, 0, 1]], float) @ flip
                transform = flip @ rotation
                augmented = cv2.warpPerspective(
                    moving, transform, (width, height), flags=self.interpolation,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                suffix = ("_hflip" if horizontal else "") + ("_vflip" if vertical else "")
                hypotheses.append(AugmentedImagePair(
                    name=f"rotation_{angle:g}{suffix}",
                    images=ImagePair(images.fixed, augmented),
                    fixed_original_to_augmented=np.eye(3, dtype=np.float64),
                    moving_original_to_augmented=transform,
                ))
        return tuple(hypotheses)
