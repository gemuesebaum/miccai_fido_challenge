"""Compact inspection of the semantic classes embedded in OCT volumes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fido_pipeline.data import FidoDataset

from .datasets import InMemoryNativeOCTProjectionDataset, oct_projection_preset
from .annotations import RawMicroscopeAnnotationReader
from .targets import OCTTargetGenerator


@dataclass(frozen=True)
class OCTClassInspection:
    case_id: str
    scenario: str
    projection_names: tuple[str, ...]
    projections: np.ndarray
    label_ids: tuple[int, ...]
    masks: np.ndarray
    projected_class_names: tuple[str, ...]
    projected_masks: np.ndarray
    projected_valid: np.ndarray


class OCTClassInspector:
    """Index native-labelled OCT cases and load only the selected case."""

    def __init__(
        self,
        raw_root: str | Path,
        *,
        scenario: str | None = None,
        projection_preset: str = "mean_std_max",
    ) -> None:
        self.raw_root = Path(raw_root)
        self.projection_specs = oct_projection_preset(projection_preset)
        self.raw = FidoDataset(self.raw_root)
        wanted = None if scenario is None else scenario.lower()
        references = tuple(
            reference for reference in self.raw.references
            if tuple((reference.volume_dir / "Segmentation").glob("*.png"))
            and (wanted is None or str(reference.scenario).lower() == wanted)
        )
        self.references = {reference.case_id: reference for reference in references}
        self.case_ids = tuple(self.references)
        if not self.case_ids:
            raise ValueError(f"no native-labelled OCT cases found for scenario={scenario!r}")

    def inspect(self, index: int = 0) -> OCTClassInspection:
        case_id = self.case_ids[index]
        dataset = InMemoryNativeOCTProjectionDataset(
            self.raw_root, case_ids=(case_id,), projection_specs=self.projection_specs,
        )
        sample = dataset[0]
        reference = self.references[case_id]
        case = self.raw.load(reference)
        annotation = RawMicroscopeAnnotationReader().load(reference)
        projected = OCTTargetGenerator(horizontal_mirror=True).generate(
            case_id=case_id,
            microscope_probability=annotation.probability,
            normalized_oct_to_microscope=case.ground_truth,
            native_shape=tuple(sample["target"].shape[-2:]),
            class_names=annotation.class_names,
        )
        return OCTClassInspection(
            case_id=case_id,
            scenario=str(sample["scenario"]),
            projection_names=dataset.projection_names,
            projections=np.asarray(sample["input"], np.float32),
            label_ids=dataset.label_ids,
            masks=np.asarray(sample["target"] >= .5),
            projected_class_names=projected.class_names,
            projected_masks=np.asarray(projected.probability >= .5),
            projected_valid=np.asarray(projected.valid[0] >= .5),
        )


class OCTClassVisualizer:
    """Show projection context, a colored class map, and every native label."""

    def show(
        self,
        inspection: OCTClassInspection,
        *,
        display_shape: tuple[int, int] = (512, 512),
        projection_index: int = 1,
        overlay_alpha: float = .65,
        columns: int = 4,
        figsize: tuple[float, float] | None = None,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        projections = np.stack([
            self._resize(channel, display_shape, nearest=False)
            for channel in inspection.projections
        ])
        masks = np.stack([
            self._resize(mask.astype(np.uint8), display_shape, nearest=True).astype(bool)
            for mask in inspection.masks
        ])
        colors = plt.get_cmap("tab20")(
            np.arange(len(inspection.label_ids)) % 20,
        )[:, :3]
        colored = np.zeros((*display_shape, 4), np.float32)
        for mask, color in zip(masks, colors, strict=True):
            colored[mask, :3] = color
            colored[mask, 3] = overlay_alpha

        panel_count = 2 + len(masks)
        rows = int(np.ceil(panel_count / columns))
        figure, axes = plt.subplots(
            rows, columns,
            figsize=figsize or (4.2 * columns, 4.0 * rows), squeeze=False,
        )
        axes = np.asarray(axes, dtype=object).ravel()
        context = projections[projection_index]
        axes[0].imshow(context, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(inspection.projection_names[projection_index])
        axes[1].imshow(context, cmap="gray", vmin=0, vmax=1)
        axes[1].imshow(colored)
        axes[1].set_title("All native OCT classes")
        axes[1].legend(
            handles=[
                Patch(color=color, label=f"label {label}")
                for label, color in zip(inspection.label_ids, colors, strict=True)
            ],
            loc="upper right", fontsize=8,
        )
        for axis, mask, label, color in zip(
            axes[2:], masks, inspection.label_ids, colors, strict=False,
        ):
            axis.imshow(context, cmap="gray", vmin=0, vmax=1)
            overlay = np.zeros((*display_shape, 4), np.float32)
            overlay[mask, :3] = color; overlay[mask, 3] = overlay_alpha
            axis.imshow(overlay)
            axis.set_title(f"label {label} · {mask.mean():.2%} area")
        for axis in axes:
            axis.axis("off")
        for axis in axes[panel_count:]:
            axis.axis("off")
        figure.suptitle(f"{inspection.case_id} · {inspection.scenario}")
        figure.tight_layout()
        return figure

    def show_projected_cf(
        self,
        inspection: OCTClassInspection,
        *,
        display_shape: tuple[int, int] = (512, 512),
        projection_index: int = 1,
        overlay_alpha: float = .65,
        columns: int = 4,
        figsize: tuple[float, float] | None = None,
    ):
        """Show CF annotations inverse-warped into this OCT en-face grid."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        context = self._resize(
            inspection.projections[projection_index], display_shape, nearest=False,
        )
        masks = np.stack([
            self._resize(mask.astype(np.uint8), display_shape, nearest=True).astype(bool)
            for mask in inspection.projected_masks
        ])
        valid = self._resize(
            inspection.projected_valid.astype(np.uint8), display_shape, nearest=True,
        ).astype(bool)
        colors = plt.get_cmap("Set1")(
            np.arange(len(inspection.projected_class_names)) % 9,
        )[:, :3]
        colored = np.zeros((*display_shape, 4), np.float32)
        for mask, color in zip(masks, colors, strict=True):
            visible = mask & valid
            colored[visible, :3] = color
            colored[visible, 3] = overlay_alpha

        panel_count = 2 + len(masks)
        rows = int(np.ceil(panel_count / columns))
        figure, axes = plt.subplots(
            rows, columns,
            figsize=figsize or (4.2 * columns, 4.0 * rows), squeeze=False,
        )
        axes = np.asarray(axes, dtype=object).ravel()
        axes[0].imshow(context, cmap="gray", vmin=0, vmax=1)
        axes[0].contour(valid, levels=[.5], colors="cyan", linewidths=.7)
        axes[0].set_title("OCT context · valid CF warp in cyan")
        axes[1].imshow(context, cmap="gray", vmin=0, vmax=1)
        axes[1].imshow(colored)
        axes[1].set_title("All homography-projected CF classes")
        axes[1].legend(
            handles=[
                Patch(color=color, label=name)
                for name, color in zip(
                    inspection.projected_class_names, colors, strict=True,
                )
            ],
            loc="upper right", fontsize=8,
        )
        for axis, mask, name, color in zip(
            axes[2:], masks, inspection.projected_class_names, colors, strict=False,
        ):
            visible = mask & valid
            overlay = np.zeros((*display_shape, 4), np.float32)
            overlay[visible, :3] = color; overlay[visible, 3] = overlay_alpha
            axis.imshow(context, cmap="gray", vmin=0, vmax=1)
            axis.imshow(overlay)
            axis.set_title(f"{name} · {visible.mean():.2%} area")
        for axis in axes:
            axis.axis("off")
        figure.suptitle(
            f"{inspection.case_id} · CF labels projected by ground-truth homography"
        )
        figure.tight_layout()
        return figure

    @staticmethod
    def _resize(image, shape, *, nearest):
        return cv2.resize(
            image, (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        )
