"""V2 mask preprocessing: one unified pass for everything v1 spread across
three separate, inconsistent dilation-based mechanisms
(``ToolObjectConsistencyPostprocessor`` at the provider level, radius 8px;
``RegistrationEvidenceAnalyzer._tool_blobs``/``clean_tool_mask`` at the
evidence level, radius 50px; ``RuleBasedMaskRegistrationPipeline.
_enforce_tool_exclusivity``, no dilation at all). Runs once, early, as a
``MaskPairProcessor`` chain, BEFORE evidence analysis ever sees the pair --
by the time branch selection runs, every tool channel and ILM already have
at most one component each, so evidence analysis no longer needs its own
redundant fragment-discovery pass.

Three stages, applied in order:

1. ``EndoilluminatorRemovalProcessor`` -- endoilluminator is rarely relevant
   and rare in the training data to begin with (CF presence_rate=0.86 but
   OCT presence_rate=0.01, per ``class_frequency_summary.json`` -- almost
   never usably visible in OCT at all), so registering against it can
   inject more noise than signal in some cases. KEPT (not removed) by
   default in ``PipelineRecipeV2`` -- ``enabled=True`` opts a specific
   recipe/trial into removing it bilaterally instead.
2. ``UnifiedObjectConsistencyProcessor`` -- the actual dilate -> discover
   components -> resolve identity (tools only, competing classes) ->
   largest-component-per-identity -> project back onto the ORIGINAL
   undilated pixels, reusing ``ToolObjectConsistencyPostprocessor`` (already
   does exactly this) for both tools (identity contested across
   forceps/endoilluminator/cannula) and ILM (no contest -- a single-member
   "identity" set, dilate+largest-component only, same mechanism).
3. ``PerClassBilateralPresenceProcessor`` -- physically zeroes (not just
   metadata) any class absent, by a PER-CLASS pixel-count threshold, in
   EITHER mask. A flat threshold cannot work: the smallest class (ILM,
   median ~317px in OCT) and the largest (vessels, median ~50,724px in CF)
   differ by 150x. Threshold per (class, modality) is
   ``max(ABSOLUTE_FLOOR_PX, RELATIVE_FRACTION * median_pixels_when_present)``,
   sourced from ground truth (``data/processed/semantic_masks_v1/
   class_frequency_summary.json``), not predictions -- see
   ``DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from fido_pipeline.training import ToolObjectConsistencyPostprocessor

from ..baseclass import MaskPairProcessor
from ..models import MaskPair

TOOL_CLASSES = ("forceps", "endoilluminator", "cannula")

# Ground-truth median pixel count when present, per (class, modality) --
# computed once from data/processed/semantic_masks_v1/class_frequency_metadata.jsonl
# (ClassFrequencyAnalyzer.overall_table), NOT predictions. Frozen here as a
# constant rather than recomputed at pipeline-build time so a
# PerClassBilateralPresenceProcessor doesn't depend on that cache file
# existing at inference time.
DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT: dict[str, dict[str, float]] = {
    "cf": {
        "vessels": 50724.0, "ilm": 610.0, "forceps": 35654.0,
        "endoilluminator": 9207.0, "cannula": 36590.0,
    },
    "oct": {
        "vessels": 3432.0, "ilm": 317.0, "forceps": 3520.0,
        "endoilluminator": 424.0, "cannula": 2786.0,
    },
}
ABSOLUTE_FLOOR_PX = 20
RELATIVE_FRACTION = 0.05


def class_presence_thresholds(
    *, modality: str, class_names: tuple[str, ...],
    median_pixels_when_present: Mapping[str, Mapping[str, float]] = DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT,
    absolute_floor_px: int = ABSOLUTE_FLOOR_PX, relative_fraction: float = RELATIVE_FRACTION,
) -> dict[str, int]:
    """``max(absolute_floor_px, relative_fraction * median_pixels_when_present)``
    per class -- see this module's own docstring for why a flat threshold
    can't work across a 150x size range. A class with no recorded median
    (unknown to the GT table) falls back to ``absolute_floor_px`` alone."""
    medians = median_pixels_when_present.get(modality, {})
    return {
        name: max(absolute_floor_px, int(round(relative_fraction * medians.get(name, 0.0))))
        for name in class_names
    }


@dataclass(slots=True)
class EndoilluminatorRemovalProcessor(MaskPairProcessor):
    """Zero ``endoilluminator`` in both masks when enabled. Off by default
    in ``PipelineRecipeV2`` (endoilluminator evidence is kept, not removed
    bilaterally) -- ``enabled=True`` opts a specific recipe/trial back into
    removing it, without removing this stage from the recipe entirely."""

    enabled: bool = True
    class_name: str = "endoilluminator"

    def process(self, pair: MaskPair) -> MaskPair:
        if not self.enabled or self.class_name not in pair.class_names:
            return pair
        index = pair.class_names.index(self.class_name)
        fixed, moving = pair.fixed.copy(), pair.moving.copy()
        fixed[index] = 0
        moving[index] = 0
        return pair.updated(
            fixed=fixed, moving=moving,
            metadata={**pair.metadata, "endoilluminator_removed": True},
        )


@dataclass(slots=True)
class UnifiedObjectConsistencyProcessor(MaskPairProcessor):
    """Dilate -> discover -> resolve identity -> keep-largest-only ->
    project back onto original pixels, applied to (a) the competing tool
    classes together and (b) ILM alone, via two independent
    ``ToolObjectConsistencyPostprocessor`` instances (identity resolution is
    a no-op over a single-member class set, so reusing it for ILM is exact,
    not an approximation). Vessels are untouched -- a single confluent
    structure, no competing identity, and always match-worthy regardless of
    fragmentation.

    ``keep_largest_component=True`` is the actual behavior change from v1's
    production default (``False``) -- "there is no tool category that has
    several components" was the whole motivation; this is where that
    becomes real.
    """

    tool_classes: tuple[str, ...] = TOOL_CLASSES
    ilm_class: str | None = "ilm"
    foreground_threshold: float = 0.5
    discovery_dilation_radius_px: int = 8
    minimum_component_pixels: int = 8
    keep_largest_component: bool = True

    def process(self, pair: MaskPair) -> MaskPair:
        fixed, moving = pair.fixed, pair.moving
        tool_indices = tuple(
            pair.class_names.index(name) for name in self.tool_classes if name in pair.class_names
        )
        if tool_indices:
            postprocessor = ToolObjectConsistencyPostprocessor(
                tool_indices, foreground_threshold=self.foreground_threshold,
                discovery_dilation_radius_px=self.discovery_dilation_radius_px,
                minimum_component_pixels=self.minimum_component_pixels,
            )
            fixed = postprocessor(
                fixed, object_consistency=True, keep_largest_component=self.keep_largest_component,
            )
            moving = postprocessor(
                moving, object_consistency=True, keep_largest_component=self.keep_largest_component,
            )
        if self.ilm_class is not None and self.ilm_class in pair.class_names:
            ilm_postprocessor = ToolObjectConsistencyPostprocessor(
                (pair.class_names.index(self.ilm_class),), foreground_threshold=self.foreground_threshold,
                discovery_dilation_radius_px=self.discovery_dilation_radius_px,
                minimum_component_pixels=self.minimum_component_pixels,
            )
            fixed = ilm_postprocessor(
                fixed, object_consistency=True, keep_largest_component=self.keep_largest_component,
            )
            moving = ilm_postprocessor(
                moving, object_consistency=True, keep_largest_component=self.keep_largest_component,
            )
        return pair.updated(
            fixed=fixed, moving=moving,
            metadata={
                **pair.metadata, "unified_object_consistency": True,
                "keep_largest_component": self.keep_largest_component,
            },
        )


@dataclass(slots=True)
class PerClassBilateralPresenceProcessor(MaskPairProcessor):
    """Physically zero (not just record in metadata) any class absent, by a
    PER-CLASS pixel-count threshold, in either mask -- see module docstring.
    Chain this AFTER ``UnifiedObjectConsistencyProcessor`` so the pixel
    counts being thresholded already reflect the cleaned-up, deduplicated
    masks, not raw speckle."""

    modality_fixed: str = "cf"
    modality_moving: str = "oct"
    threshold: float = 0.5
    absolute_floor_px: int = ABSOLUTE_FLOOR_PX
    relative_fraction: float = RELATIVE_FRACTION
    median_pixels_when_present: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT,
    )

    def process(self, pair: MaskPair) -> MaskPair:
        fixed_thresholds = class_presence_thresholds(
            modality=self.modality_fixed, class_names=pair.class_names,
            median_pixels_when_present=self.median_pixels_when_present,
            absolute_floor_px=self.absolute_floor_px, relative_fraction=self.relative_fraction,
        )
        moving_thresholds = class_presence_thresholds(
            modality=self.modality_moving, class_names=pair.class_names,
            median_pixels_when_present=self.median_pixels_when_present,
            absolute_floor_px=self.absolute_floor_px, relative_fraction=self.relative_fraction,
        )
        fixed_counts = (pair.fixed >= self.threshold).sum(axis=(1, 2))
        moving_counts = (pair.moving >= self.threshold).sum(axis=(1, 2))
        bilateral = np.array([
            fixed_counts[index] >= fixed_thresholds[name] and moving_counts[index] >= moving_thresholds[name]
            for index, name in enumerate(pair.class_names)
        ])
        fixed, moving = pair.fixed.copy(), pair.moving.copy()
        inactive = np.flatnonzero(~bilateral)
        fixed[inactive] = 0
        moving[inactive] = 0
        bilateral_classes = tuple(name for name, keep in zip(pair.class_names, bilateral) if keep)
        return pair.updated(
            fixed=fixed, moving=moving,
            metadata={
                **pair.metadata,
                "active_class_indices": tuple(np.flatnonzero(bilateral)),
                "bilateral_classes": bilateral_classes,
                "per_class_presence_thresholds": {
                    "fixed": fixed_thresholds, "moving": moving_thresholds,
                },
            },
        )
