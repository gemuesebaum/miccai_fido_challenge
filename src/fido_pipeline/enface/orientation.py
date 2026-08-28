"""Explicit, coordinate-preserving orientation changes for en-face images."""

from __future__ import annotations

import numpy as np

from .baseclass import EnfaceResult


class EnfaceOrienter:
    """Flip and rotate an en-face image while retaining pixel coordinates.

    Operations are applied in this order: vertical flip, horizontal flip,
    then ``np.rot90`` quarter turns. Positive turns are counter-clockwise and
    negative turns are clockwise.
    """

    def __init__(
        self,
        *,
        flip_vertical: bool = False,
        flip_horizontal: bool = False,
        rotate_quarter_turns: int = 0,
    ) -> None:
        self.flip_vertical = bool(flip_vertical)
        self.flip_horizontal = bool(flip_horizontal)
        self.rotate_quarter_turns = int(rotate_quarter_turns) % 4

    def orient(self, result: EnfaceResult) -> EnfaceResult:
        image = result.image
        height, width = image.shape
        # Each matrix maps coordinates after the operation back to coordinates
        # before it, so the final matrix maps oriented pixels to source pixels.
        oriented_to_input = np.eye(3, dtype=np.float64)

        if self.flip_vertical:
            image = np.flipud(image)
            oriented_to_input = oriented_to_input @ np.array(
                [[1, 0, 0], [0, -1, height - 1], [0, 0, 1]], dtype=np.float64
            )
        if self.flip_horizontal:
            image = np.fliplr(image)
            oriented_to_input = oriented_to_input @ np.array(
                [[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64
            )

        for _ in range(self.rotate_quarter_turns):
            old_height, old_width = image.shape
            image = np.rot90(image, 1)
            # CCW output (x', y') maps to input (old_width-1-y', x').
            oriented_to_input = oriented_to_input @ np.array(
                [[0, -1, old_width - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64
            )

        operations = []
        if self.flip_vertical:
            operations.append("flip_vertical")
        if self.flip_horizontal:
            operations.append("flip_horizontal")
        if self.rotate_quarter_turns:
            operations.append(f"rot90_ccw_x{self.rotate_quarter_turns}")
        return EnfaceResult(
            image=np.ascontiguousarray(image, dtype=np.float32),
            method=result.method + ("_" + "_".join(operations) if operations else ""),
            source_shape=result.source_shape,
            transform_to_volume=result.transform_to_volume @ oriented_to_input,
            runtime_ms=result.runtime_ms,
            diagnostics={
                **result.diagnostics,
                "orientation_operations": tuple(operations),
                "oriented_to_input": oriented_to_input,
                "pre_orientation_shape": result.image.shape,
                "oriented_shape": image.shape,
            },
        )
