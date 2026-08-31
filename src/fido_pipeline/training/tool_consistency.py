"""Object-level consistency for mutually exclusive surgical-tool masks."""

from __future__ import annotations

import numpy as np
import cv2


class ToolObjectConsistencyPostprocessor:
    """Assign one tool identity to every connected tool-union component.

    A dilated union discovers nearby fragments belonging to the same object.
    Dilation never changes object extent in the returned mask. The mean class
    probability on the original pixels determines the component's identity.
    """

    def __init__(
        self, tool_indices: tuple[int, ...], *, foreground_threshold: float = .5,
        connectivity: int = 2, minimum_component_pixels: int = 8,
        discovery_dilation_radius_px: int = 8,
    ) -> None:
        self.tool_indices = tuple(map(int, tool_indices))
        self.foreground_threshold = float(foreground_threshold)
        self.connectivity = int(connectivity)
        self.minimum_component_pixels = int(minimum_component_pixels)
        self.discovery_dilation_radius_px = int(discovery_dilation_radius_px)
        if not self.tool_indices:
            raise ValueError("at least one tool index is required")
        if self.discovery_dilation_radius_px < 0:
            raise ValueError("discovery_dilation_radius_px must be non-negative")

    def __call__(self, probability: np.ndarray) -> np.ndarray:
        if probability.ndim != 3:
            raise ValueError("probability must have shape CxHxW")
        result = np.asarray(probability, dtype=np.float32).copy()
        tools = result[np.asarray(self.tool_indices)]
        union = tools.max(axis=0) >= self.foreground_threshold
        discovery_union = union.astype(np.uint8)
        if self.discovery_dilation_radius_px:
            radius = self.discovery_dilation_radius_px
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1),
            )
            discovery_union = cv2.dilate(discovery_union, kernel, iterations=1)
        connectivity = 8 if self.connectivity == 2 else 4
        count, components = cv2.connectedComponents(
            discovery_union, connectivity=connectivity,
        )
        consistent = np.zeros_like(tools)
        for component_id in range(1, count):
            # Dilation is used only to discover which original fragments belong
            # together. It must never enlarge the returned tool geometry.
            component = (components == component_id) & union
            if int(component.sum()) < self.minimum_component_pixels:
                continue
            identity = int(np.argmax(tools[:, component].mean(axis=1)))
            consistent[identity, component] = tools[:, component].max(axis=0)
        result[np.asarray(self.tool_indices)] = consistent
        return result
