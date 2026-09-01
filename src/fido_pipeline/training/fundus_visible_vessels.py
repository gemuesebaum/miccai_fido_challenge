"""Inspect tool-occlusion cleaning of color-fundus vessel targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.data import FidoDataset

from .annotations import RawMicroscopeAnnotationReader


@dataclass(frozen=True)
class FundusVisibleVesselInspection:
    case_id: str
    scenario: str
    image: np.ndarray
    original_vessels: np.ndarray
    visible_vessels: np.ndarray
    removed_vessels: np.ndarray
    tool_names: tuple[str, ...]
    tool_masks: np.ndarray
    tool_union: np.ndarray


class FundusVisibleVesselInspector:
    """Load one CF case and remove every annotated tool from its vessel mask."""

    TOOL_NAMES = ("forceps", "endoilluminator", "cannula")

    def __init__(self, raw_root: str | Path, *, scenario: str | None = None) -> None:
        self.raw_root = Path(raw_root)
        self.raw = FidoDataset(self.raw_root)
        self.annotations = RawMicroscopeAnnotationReader()
        wanted = None if scenario is None else self._normalize_scenario(scenario)
        references = tuple(
            reference for reference in self.raw.references
            if self.annotations.available(reference)
            and (wanted is None or reference.scenario == wanted)
        )
        if not references:
            raise ValueError(f"no annotated CF cases found for scenario={scenario!r}")
        self.references = references
        self.case_ids = tuple(reference.case_id for reference in references)

    def inspect(self, index: int = 0) -> FundusVisibleVesselInspection:
        reference = self.references[index]
        annotation = self.annotations.load(reference)
        channels = {
            name: annotation.probability[position] >= .5
            for position, name in enumerate(annotation.class_names)
        }
        tool_masks = np.stack([channels[name] for name in self.TOOL_NAMES])
        tool_union = np.any(tool_masks, axis=0)
        original = channels["vessels"]
        visible = original & ~tool_union
        with Image.open(reference.microscope_path) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.uint8)
        return FundusVisibleVesselInspection(
            case_id=reference.case_id,
            scenario=reference.scenario,
            image=image,
            original_vessels=original,
            visible_vessels=visible,
            removed_vessels=original & tool_union,
            tool_names=self.TOOL_NAMES,
            tool_masks=tool_masks,
            tool_union=tool_union,
        )

    @staticmethod
    def _normalize_scenario(value: str) -> str:
        text = str(value).strip()
        suffix = text.lower().replace("scenario", "").strip(" _-")
        return f"Scenario_{int(suffix):02d}" if suffix.isdigit() else text


class FundusVisibleVesselVisualizer:
    """Show original and tool-occlusion-cleaned CF vessel supervision."""

    def show(
        self,
        inspection: FundusVisibleVesselInspection,
        *,
        overlay_alpha: float = .70,
        figsize: tuple[float, float] = (18, 11),
    ):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        image = inspection.image
        original = inspection.original_vessels
        visible = inspection.visible_vessels
        removed = inspection.removed_vessels
        tool_colors = plt.get_cmap("Set1")(np.arange(len(inspection.tool_names)))[:, :3]
        tool_overlay = np.zeros((*original.shape, 4), np.float32)
        for mask, color in zip(inspection.tool_masks, tool_colors, strict=True):
            tool_overlay[mask, :3] = color
            tool_overlay[mask, 3] = overlay_alpha

        figure, axes = plt.subplots(2, 3, figsize=figsize, squeeze=False)
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Raw CF image")
        axes[0, 1].imshow(image)
        axes[0, 1].imshow(np.ma.masked_where(~original, original), cmap="Greens", alpha=overlay_alpha)
        axes[0, 1].set_title(f"Original vessel mask · {original.mean():.2%} area")
        axes[0, 2].imshow(image)
        axes[0, 2].imshow(tool_overlay)
        axes[0, 2].set_title("Occluding tool annotations")
        axes[0, 2].legend(
            handles=[
                Patch(color=color, label=name)
                for name, color in zip(inspection.tool_names, tool_colors, strict=True)
            ],
            loc="upper right",
        )
        axes[1, 0].imshow(image)
        axes[1, 0].imshow(np.ma.masked_where(~visible, visible), cmap="Greens", alpha=overlay_alpha)
        axes[1, 0].set_title(f"Clean visible vessels · {visible.mean():.2%} area")
        axes[1, 1].imshow(image)
        axes[1, 1].imshow(np.ma.masked_where(~removed, removed), cmap="Reds", alpha=.9)
        axes[1, 1].set_title(f"Removed vessel pixels · {int(removed.sum()):,}")
        comparison = np.zeros((*original.shape, 3), np.float32)
        comparison[..., 1] = visible
        comparison[..., 0] = removed
        axes[1, 2].imshow(comparison)
        axes[1, 2].set_title("Visible green / removed red")
        for axis in axes.flat:
            axis.axis("off")
        figure.suptitle(
            f"{inspection.case_id} · vessels AND NOT "
            "(forceps OR endoilluminator OR cannula)"
        )
        figure.tight_layout()
        return figure
