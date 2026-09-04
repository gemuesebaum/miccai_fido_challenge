"""Convert scenario-dependent native OCT labels into stable semantic classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .oct_class_inspection import OCTClassInspection


@dataclass(frozen=True)
class OCTSemanticTarget:
    case_id: str
    scenario: str
    class_names: tuple[str, ...]
    masks: np.ndarray
    tool_class: str
    diagnostics: dict[str, float | str]


class Label7DonutILMExtractor:
    """Recover ILM as the central background component enclosed by label 7."""

    def __init__(
        self,
        *,
        closing_radius: int = 2,
        minimum_area: int = 8,
        maximum_area_fraction: float = .25,
    ) -> None:
        self.closing_radius = int(closing_radius)
        self.minimum_area = int(minimum_area)
        self.maximum_area_fraction = float(maximum_area_fraction)
        if self.closing_radius < 0 or self.minimum_area < 1:
            raise ValueError("closing_radius must be non-negative and minimum_area positive")
        if not 0 < self.maximum_area_fraction < 1:
            raise ValueError("maximum_area_fraction must be in (0, 1)")

    def extract(self, label_7: np.ndarray) -> tuple[np.ndarray, dict[str, float | str]]:
        import cv2

        ring = np.asarray(label_7, dtype=np.uint8)
        if not ring.any():
            return np.zeros_like(ring, dtype=bool), {
                "ilm_strategy": "label_7_central_donut_hole",
                "ilm_status": "empty_label_7",
                "label_7_closing_radius": str(self.closing_radius),
                "enclosed_hole_candidates": "0",
                "selected_hole_area": 0.0,
                "selected_hole_area_fraction": 0.0,
                "selected_hole_center_distance": "unavailable",
            }
        if self.closing_radius:
            diameter = 2 * self.closing_radius + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
            closed = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, kernel)
        else:
            closed = ring
        background = (closed == 0).astype(np.uint8)
        count, components, statistics, centroids = cv2.connectedComponentsWithStats(
            background, connectivity=8,
        )
        height, width = ring.shape
        maximum_area = self.maximum_area_fraction * ring.size
        candidates = []
        for component in range(1, count):
            x, y, component_width, component_height, area = statistics[component]
            touches_border = (
                x == 0 or y == 0
                or x + component_width == width
                or y + component_height == height
            )
            if not touches_border and self.minimum_area <= area <= maximum_area:
                candidates.append(component)
        if not candidates:
            return np.zeros_like(ring, dtype=bool), {
                "ilm_strategy": "label_7_central_donut_hole",
                "ilm_status": "no_enclosed_hole",
                "label_7_closing_radius": str(self.closing_radius),
                "enclosed_hole_candidates": "0",
                "selected_hole_area": 0.0,
                "selected_hole_area_fraction": 0.0,
                "selected_hole_center_distance": "unavailable",
            }
        ring_y, ring_x = np.nonzero(closed)
        ring_center = np.asarray((ring_x.mean(), ring_y.mean()), np.float64)
        selected = min(
            candidates,
            key=lambda component: float(np.linalg.norm(centroids[component] - ring_center)),
        )
        ilm = components == selected
        return ilm, {
            "ilm_strategy": "label_7_central_donut_hole",
            "ilm_status": "recovered",
            "label_7_closing_radius": str(self.closing_radius),
            "enclosed_hole_candidates": str(len(candidates)),
            "selected_hole_area": float(ilm.sum()),
            "selected_hole_area_fraction": float(ilm.mean()),
            "selected_hole_center_distance": float(
                np.linalg.norm(centroids[selected] - ring_center)
            ),
        }


class HomographyFilteredComponentExtractor:
    """Keep native connected component(s) supported by a projected CF class.

    Generic: works for any candidate region plus any single projected CF
    class mask -- ``component_label`` only names the class for diagnostics.
    Originally written for ILM (label_2 minus label_1); also used to split
    endoilluminator out of the native instrument region, since native OCT
    labels give endoilluminator no ID of its own (see
    ``NativeOCTSemanticMapper``) -- it silently shares the scenario's
    declared tool label unless recovered this way.
    """

    def __init__(
        self, *, component_label: str = "ilm", connectivity: int = 8, minimum_area: int = 1,
        minimum_components: int = 1,
    ) -> None:
        self.component_label = str(component_label)
        self.connectivity = int(connectivity)
        self.minimum_area = int(minimum_area)
        self.minimum_components = int(minimum_components)
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        if self.minimum_area < 1:
            raise ValueError("minimum_area must be positive")
        if self.minimum_components < 1:
            raise ValueError("minimum_components must be positive")

    def extract(
        self,
        candidate: np.ndarray,
        projected_cf_mask: np.ndarray,
        valid: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float | str]]:
        import cv2

        label = self.component_label
        candidate = np.asarray(candidate, dtype=bool) & np.asarray(valid, dtype=bool)
        reference = np.asarray(projected_cf_mask, dtype=bool) & np.asarray(valid, dtype=bool)
        count, components, statistics, _ = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8), connectivity=self.connectivity,
        )
        records = []
        for component in range(1, count):
            area = int(statistics[component, cv2.CC_STAT_AREA])
            if area < self.minimum_area:
                continue
            mask = components == component
            overlap = int((mask & reference).sum())
            records.append((component, overlap, area))
        # A single coherent component is never split off, no matter how much
        # a projected CF mask overlaps it -- with only one candidate, "most
        # overlap" is satisfied by any nonzero overlap at all, so a small
        # registration/projection error at the blob's edge would otherwise
        # silently reassign the WHOLE component (e.g. all of forceps)
        # instead of nothing. Requiring the region to already be genuinely
        # disconnected (>=minimum_components) before ever attempting a split
        # rules that out; the projected mask then only decides WHICH already
        # existing component it is, never conjures a new boundary.
        if len(records) < self.minimum_components:
            return np.zeros_like(candidate), {
                f"{label}_strategy": "cf_component_filter",
                f"{label}_status": "too_few_disconnected_components",
                f"{label}_candidate_components": str(len(records)),
                f"{label}_overlapping_components": "0",
                f"{label}_selected_component_area": 0.0,
                f"{label}_selected_overlap_pixels": 0.0,
            }
        supported = [record for record in records if record[1] > 0]
        if not supported:
            return np.zeros_like(candidate), {
                f"{label}_strategy": "cf_component_filter",
                f"{label}_status": f"no_component_overlaps_projected_cf_{label}",
                f"{label}_candidate_components": str(len(records)),
                f"{label}_overlapping_components": "0",
                f"{label}_selected_component_area": 0.0,
                f"{label}_selected_overlap_pixels": 0.0,
            }
        # Intersection count is intentionally used instead of Dice: the CF mask
        # identifies which native component is this class, while its boundary
        # is retained entirely from the native label-derived candidate.
        selected, overlap, area = max(supported, key=lambda item: (item[1], -item[2]))
        result = components == selected
        return result, {
            f"{label}_strategy": "cf_component_filter",
            f"{label}_status": "recovered",
            f"{label}_candidate_components": str(len(records)),
            f"{label}_overlapping_components": str(len(supported)),
            f"{label}_selected_component_area": float(area),
            f"{label}_selected_overlap_pixels": float(overlap),
            f"{label}_selected_component_cf_containment": float(overlap / area),
        }


# Backward-compatible name -- this class was never actually ILM-specific.
HomographyFilteredILMExtractor = HomographyFilteredComponentExtractor


class NativeOCTSemanticMapper:
    """Derive vessels, ILM, forceps and cannula from native OCT regions.

    Labels 1 and 2 are construction regions, label 3 is vasculature, and the
    instrument is the complement of label 2. Instrument identity is specified
    per scenario because native component IDs are not globally semantic.
    """

    CLASS_NAMES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")
    DEFAULT_SCENARIO_TO_TOOL = {
        "Scenario_01": "forceps",
        "Scenario_02": "cannula",
        "Scenario_03": "forceps",
        "Scenario_04": "forceps",
        "Scenario_05": "cannula",
        "Scenario_06": "forceps",
        "Scenario_07": "forceps",
        "Scenario_08": "cannula",
        "Scenario_09": "forceps",
        "Scenario_10": "cannula",
    }
    DEFAULT_SCENARIO_TOOL_LABELS = {
        "Scenario_01": (8, 12),
        "Scenario_02": (9, 12),
        "Scenario_03": (8, 12),
        "Scenario_04": (8, 12),
        "Scenario_05": (9, 12),
        "Scenario_06": (8, 12),
        "Scenario_07": (8, 12),
        "Scenario_08": (9, 12),
        "Scenario_09": (8, 12),
        "Scenario_10": (9, 12),
    }

    def __init__(
        self,
        scenario_to_tool: Mapping[str, str] | None = None,
        *,
        scenario_tool_labels: Mapping[str, tuple[int, ...]] | None = None,
        ilm_extractor: HomographyFilteredComponentExtractor | None = None,
        endoilluminator_extractor: HomographyFilteredComponentExtractor | None = None,
    ) -> None:
        self.scenario_to_tool = dict(self.DEFAULT_SCENARIO_TO_TOOL)
        if scenario_to_tool:
            self.scenario_to_tool.update({
                self._normalize_scenario(key): str(value).lower()
                for key, value in scenario_to_tool.items()
            })
        invalid = {
            scenario: tool for scenario, tool in self.scenario_to_tool.items()
            if tool not in {"forceps", "cannula"}
        }
        if invalid:
            raise ValueError(f"tool mappings must be forceps or cannula: {invalid}")
        self.scenario_tool_labels = dict(self.DEFAULT_SCENARIO_TOOL_LABELS)
        if scenario_tool_labels:
            self.scenario_tool_labels.update({
                self._normalize_scenario(key): tuple(map(int, value))
                for key, value in scenario_tool_labels.items()
            })
        self.ilm_extractor = ilm_extractor or HomographyFilteredComponentExtractor(
            component_label="ilm",
        )
        # Native OCT labels give endoilluminator no ID of its own -- when it
        # appears, it shares whichever label the scenario's declared tool
        # (forceps/cannula) uses. Recover it the same way ILM is recovered:
        # a connected component of the (otherwise scenario-tool-assigned)
        # instrument region, kept only where it is supported by the
        # homography-projected CF endoilluminator mask.
        # minimum_components=2 (unlike ILM's default of 1): only ever split
        # the instrument region when it is ALREADY genuinely disconnected
        # into >=2 separate native blobs. A single coherent tool component
        # must never be reassigned wholesale just because a projection/
        # registration error lets it graze the projected CF mask's edge.
        self.endoilluminator_extractor = endoilluminator_extractor or HomographyFilteredComponentExtractor(
            component_label="endoilluminator", minimum_components=2,
        )

    def map(self, inspection: OCTClassInspection) -> OCTSemanticTarget:
        native = {
            int(label): np.asarray(mask, dtype=bool)
            for label, mask in zip(
                inspection.label_ids, inspection.masks, strict=True,
            )
        }
        missing = tuple(label for label in (1, 2) if label not in native)
        if missing:
            raise ValueError(
                f"{inspection.case_id} lacks required native labels {missing}; "
                f"available={tuple(native)}"
            )
        scenario = self._normalize_scenario(inspection.scenario)
        try:
            tool_class = self.scenario_to_tool[scenario]
        except KeyError as error:
            raise ValueError(
                f"No forceps/cannula identity configured for {scenario}. Pass an "
                "explicit scenario_to_tool override after inspection."
            ) from error

        label_1, label_2 = native[1], native[2]
        try:
            component_ids = self.scenario_tool_labels[scenario]
        except KeyError as error:
            raise ValueError(f"No native tool-component labels configured for {scenario}") from error
        missing_components = tuple(label for label in component_ids if label not in native)
        component_union = np.zeros_like(label_2)
        for label in component_ids:
            if label in native:
                component_union |= native[label]
        # Inverse label 2 identifies the tool region but can contain isolated
        # noise. Explicit scenario tool components provide independent support.
        instrument = (~label_2) & component_union
        try:
            projected_ilm_index = inspection.projected_class_names.index("ilm")
        except ValueError as error:
            raise ValueError("projected CF annotations do not contain an ILM class") from error
        try:
            projected_endo_index = inspection.projected_class_names.index("endoilluminator")
        except ValueError as error:
            raise ValueError(
                "projected CF annotations do not contain an endoilluminator class"
            ) from error
        ilm_candidate = label_2 & ~label_1
        ilm, ilm_diagnostics = self.ilm_extractor.extract(
            ilm_candidate,
            inspection.projected_masks[projected_ilm_index],
            inspection.projected_valid,
        )
        # Native labels give endoilluminator no ID of its own -- it is
        # otherwise silently folded into `instrument` under whichever tool
        # class this scenario declares. Recover any endoilluminator-shaped
        # component of `instrument` before the forceps/cannula split below,
        # using the same homography-projected-CF-overlap strategy as ILM.
        endoilluminator, endoilluminator_diagnostics = self.endoilluminator_extractor.extract(
            instrument,
            inspection.projected_masks[projected_endo_index],
            inspection.projected_valid,
        )
        tool_component = instrument & ~endoilluminator
        vessels_original = native.get(3, np.zeros_like(label_2))
        vessels = vessels_original & ~instrument
        forceps = tool_component if tool_class == "forceps" else np.zeros_like(tool_component)
        cannula = tool_component if tool_class == "cannula" else np.zeros_like(tool_component)
        intersection = int((instrument & component_union).sum())
        denominator = int(instrument.sum() + component_union.sum())
        component_dice = (2 * intersection / denominator) if denominator else 1.0
        component_containment = (
            intersection / int(component_union.sum()) if component_union.any() else 0.0
        )
        return OCTSemanticTarget(
            case_id=inspection.case_id,
            scenario=scenario,
            class_names=self.CLASS_NAMES,
            masks=np.stack((vessels, ilm, forceps, endoilluminator, cannula)),
            tool_class=tool_class,
            diagnostics={
                "tool_class": tool_class,
                "component_labels": ",".join(map(str, component_ids)),
                "missing_component_labels": ",".join(map(str, missing_components)),
                "tool_derivation": "not_label_2_intersection_explicit_tool_components",
                "native_vessel_label_present": str(3 in native),
                "derived_tool_vs_components_dice": float(component_dice),
                "component_containment_in_derived_tool": float(component_containment),
                "instrument_area_fraction": float(instrument.mean()),
                "tool_component_area_fraction": float(tool_component.mean()),
                "vessel_pixels_removed_by_tool": float(
                    (vessels_original & instrument).sum()
                ),
                "ilm_area_fraction": float(ilm.mean()),
                "endoilluminator_area_fraction": float(endoilluminator.mean()),
                **ilm_diagnostics,
                **endoilluminator_diagnostics,
            },
        )

    @staticmethod
    def _normalize_scenario(value: str) -> str:
        text = str(value).strip()
        suffix = text.lower().replace("scenario", "").strip(" _-")
        if suffix.isdigit():
            return f"Scenario_{int(suffix):02d}"
        return text


class OCTSemanticComparisonVisualizer:
    """Compare derived native semantics against homography-projected CF masks."""

    def show(
        self,
        inspection: OCTClassInspection,
        semantic: OCTSemanticTarget,
        *,
        display_shape: tuple[int, int] = (512, 512),
        projection_index: int = 1,
        threshold_valid: bool = True,
        figsize: tuple[float, float] = (15, 15),
    ):
        import cv2
        import matplotlib.pyplot as plt

        resize = lambda image, nearest: cv2.resize(
            np.asarray(image, dtype=np.uint8 if nearest else np.float32),
            (display_shape[1], display_shape[0]),
            interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        )
        context = resize(inspection.projections[projection_index], False)
        valid = resize(inspection.projected_valid, True).astype(bool)
        projected = {
            name: resize(mask, True).astype(bool)
            for name, mask in zip(
                inspection.projected_class_names,
                inspection.projected_masks,
                strict=True,
            )
        }
        native = {
            name: resize(mask, True).astype(bool)
            for name, mask in zip(semantic.class_names, semantic.masks, strict=True)
        }
        figure, axes = plt.subplots(len(semantic.class_names), 3, figsize=figsize, squeeze=False)
        for row, name in enumerate(semantic.class_names):
            derived = native[name] & valid if threshold_valid else native[name]
            reference = projected[name] & valid
            intersection = int((derived & reference).sum())
            denominator = int(derived.sum() + reference.sum())
            dice = 2 * intersection / denominator if denominator else 1.0
            axes[row, 0].imshow(context, cmap="gray", vmin=0, vmax=1)
            axes[row, 0].imshow(np.ma.masked_where(~derived, derived), cmap="Greens", alpha=.65)
            axes[row, 0].set_title(f"Derived native · {name}")
            axes[row, 1].imshow(context, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].imshow(np.ma.masked_where(~reference, reference), cmap="Reds", alpha=.65)
            axes[row, 1].set_title(f"Projected CF · {name}")
            rgb = np.zeros((*display_shape, 3), np.float32)
            rgb[..., 0] = reference
            rgb[..., 1] = derived
            axes[row, 2].imshow(rgb)
            axes[row, 2].set_title(f"native green / CF red · Dice={dice:.3f}")
        for axis in axes.flat:
            axis.axis("off")
        figure.suptitle(
            f"{semantic.case_id} · derived four-class semantics · "
            f"tool={semantic.tool_class} · ILM=homography-filtered label-1/2 component"
        )
        figure.tight_layout()
        return figure
