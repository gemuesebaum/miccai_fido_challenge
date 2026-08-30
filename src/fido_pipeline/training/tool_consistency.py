"""Object-level consistency for mutually exclusive surgical-tool masks."""

from __future__ import annotations

import numpy as np


class ToolObjectConsistencyPostprocessor:
    """Assign one tool identity to every connected tool-union component.

    The union determines object extent. The mean class probability inside each
    component determines its single identity, preventing one instrument from
    being emitted as adjacent fragments of several tool classes.
    """

    def __init__(
        self, tool_indices: tuple[int, ...], *, foreground_threshold: float = .5,
        connectivity: int = 2, minimum_component_pixels: int = 8,
    ) -> None:
        self.tool_indices = tuple(map(int, tool_indices))
        self.foreground_threshold = float(foreground_threshold)
        self.connectivity = int(connectivity)
        self.minimum_component_pixels = int(minimum_component_pixels)
        if not self.tool_indices:
            raise ValueError("at least one tool index is required")

    def __call__(self, probability: np.ndarray) -> np.ndarray:
        try:
            from scipy import ndimage
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "ToolObjectConsistencyPostprocessor requires scipy; install the "
                "optional analysis dependencies before using this postprocessor."
            ) from error
        if probability.ndim != 3:
            raise ValueError("probability must have shape CxHxW")
        result = np.asarray(probability, dtype=np.float32).copy()
        tools = result[np.asarray(self.tool_indices)]
        union = tools.max(axis=0) >= self.foreground_threshold
        structure = ndimage.generate_binary_structure(2, self.connectivity)
        components, count = ndimage.label(union, structure=structure)
        consistent = np.zeros_like(tools)
        for component_id in range(1, count + 1):
            component = components == component_id
            if int(component.sum()) < self.minimum_component_pixels:
                continue
            identity = int(np.argmax(tools[:, component].mean(axis=1)))
            consistent[identity, component] = tools[:, component].max(axis=0)
        result[np.asarray(self.tool_indices)] = consistent
        return result
