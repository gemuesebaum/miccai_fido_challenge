"""Object-level consistency for mutually exclusive surgical-tool masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cv2


@dataclass(frozen=True, slots=True)
class ToolConsistencyDiagnostics:
    """Per-tool-channel masks explaining a largest-component decision.

    ``undilated_mask`` is the resolved tool mask before largest-component
    filtering (identity-resolved when object consistency ran, otherwise the
    plain per-class threshold) -- it never reflects the dilated discovery
    geometry. ``kept_mask``/``discarded_mask`` partition it according to the
    largest-component filter, even though that filter's grouping used the
    dilated components whenever object consistency ran.
    """

    undilated_mask: np.ndarray
    kept_mask: np.ndarray
    discarded_mask: np.ndarray


class ToolObjectConsistencyPostprocessor:
    """Assign one tool identity to every connected tool-union component.

    A dilated union discovers nearby fragments belonging to the same object.
    Dilation never changes object extent in the returned mask. The mean class
    probability on the original pixels determines the component's identity.

    Two independent behaviors are available per call:

    - ``object_consistency`` resolves one identity per dilated-discovered
      component, as above. When disabled, each tool channel is thresholded
      independently and no identity arbitration happens.
    - ``keep_largest_component`` keeps only the single largest component per
      tool class and zeroes every smaller one. When combined with
      ``object_consistency``, "largest" is decided using the same
      dilation-discovered components as identity resolution; disabled, it
      falls back to plain (undilated) per-class connected components.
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

    def __call__(
        self, probability: np.ndarray, *, object_consistency: bool = True,
        keep_largest_component: bool = False, return_diagnostics: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, ToolConsistencyDiagnostics]:
        if probability.ndim != 3:
            raise ValueError("probability must have shape CxHxW")
        result = np.asarray(probability, dtype=np.float32).copy()
        tools = result[np.asarray(self.tool_indices)]
        connectivity = 8 if self.connectivity == 2 else 4

        if object_consistency:
            union = tools.max(axis=0) >= self.foreground_threshold
            tools_result, undilated_mask, kept_mask = self._resolve_identity(
                tools, union, connectivity, keep_largest_component,
            )
        else:
            undilated_mask = tools >= self.foreground_threshold
            kept_mask = (
                self._largest_per_class(undilated_mask, connectivity)
                if keep_largest_component else undilated_mask
            )
            tools_result = np.where(kept_mask, tools, 0.)

        result[np.asarray(self.tool_indices)] = tools_result
        if not return_diagnostics:
            return result
        diagnostics = ToolConsistencyDiagnostics(
            undilated_mask=undilated_mask, kept_mask=kept_mask,
            discarded_mask=undilated_mask & ~kept_mask,
        )
        return result, diagnostics

    def _resolve_identity(self, tools, union, connectivity, keep_largest_component):
        discovery_union = union.astype(np.uint8)
        if self.discovery_dilation_radius_px:
            radius = self.discovery_dilation_radius_px
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1),
            )
            discovery_union = cv2.dilate(discovery_union, kernel, iterations=1)
        count, components = cv2.connectedComponents(discovery_union, connectivity=connectivity)
        consistent = np.zeros_like(tools)
        # identity -> (pixel_count, component_mask), kept only for the biggest
        # dilated-discovered component seen so far for that identity.
        largest_by_identity: dict[int, tuple[int, np.ndarray]] = {}
        for component_id in range(1, count):
            # Dilation is used only to discover which original fragments belong
            # together. It must never enlarge the returned tool geometry.
            component = (components == component_id) & union
            pixels = int(component.sum())
            if pixels < self.minimum_component_pixels:
                continue
            identity = int(np.argmax(tools[:, component].mean(axis=1)))
            consistent[identity, component] = tools[:, component].max(axis=0)
            current = largest_by_identity.get(identity)
            if current is None or pixels > current[0]:
                largest_by_identity[identity] = (pixels, component)
        undilated_mask = consistent > 0
        if not keep_largest_component:
            return consistent, undilated_mask, undilated_mask
        kept_mask = np.zeros_like(undilated_mask)
        for identity, (_, component) in largest_by_identity.items():
            kept_mask[identity] = component
        consistent = np.where(kept_mask, consistent, 0.)
        return consistent, undilated_mask, kept_mask

    def _largest_per_class(self, per_class_mask, connectivity):
        kept_mask = np.zeros_like(per_class_mask)
        for class_index in range(per_class_mask.shape[0]):
            class_mask = per_class_mask[class_index].astype(np.uint8)
            if not class_mask.any():
                continue
            count, components = cv2.connectedComponents(class_mask, connectivity=connectivity)
            sizes = [
                (component_id, int((components == component_id).sum()))
                for component_id in range(1, count)
            ]
            best_id = max(sizes, key=lambda pair: pair[1])[0]
            kept_mask[class_index] = components == best_id
        return kept_mask
