"""Shared drawing helpers and the colour scheme of all demo figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from fido_pipeline import demo_data as du

plt.rcParams["savefig.dpi"] = 90

PREDICTION_COLOUR = "yellow"
GROUND_TRUTH_COLOUR = "cyan"
BRANCH_COLOURS = {"tool_guided_vessel": "tab:blue", "tool_only": "tab:orange"}
CLASS_LABELS = {"vessels": "vessels", "ilm": "ILM", "forceps": "forceps",
                "endoilluminator": "endoilluminator", "cannula": "cannula"}


def finish(figure: Figure, save_path: str | Path | None, display: bool) -> Figure | None:
    """Save and show a figure. Returned only when not displayed, so notebooks never render it twice."""
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=110, bbox_inches="tight")
    if display:
        plt.show()
        return None
    return figure


def closed(corners: np.ndarray) -> np.ndarray:
    return np.vstack([corners, corners[:1]])


def draw_field(ax, homography, *, colour: str, dashed: bool = False, label: str | None = None,
               linewidth: float = 2.0) -> None:
    """Outline of the OCT scan field mapped by a FIDO homography."""
    ax.plot(*closed(du.project(homography, du.FULL_FIELD)).T, color=colour, linewidth=linewidth,
            linestyle="--" if dashed else "-", label=label)


def class_legend(class_names=du.CLASS_NAMES) -> list[Patch]:
    return [Patch(color=np.array(du.CLASS_COLOURS[name]) / 255, label=CLASS_LABELS[name]) for name in class_names]


def image_axes(rows: int, columns: int, panel_size: tuple[float, float]):
    figure, axes = plt.subplots(rows, columns, figsize=(columns * panel_size[0], rows * panel_size[1]),
                                squeeze=False, constrained_layout=True)
    for ax in axes.flat:
        ax.axis("off")
    return figure, axes


class ImagePanels:
    """A row of images with titles."""

    def __init__(self, images, titles) -> None:
        self.images = [np.asarray(image) for image in images]
        self.titles = list(titles)

    def show(self, *, panel_size: tuple[float, float] = (6.5, 6.5), save_path=None, display: bool = True):
        figure, axes = image_axes(1, len(self.images), panel_size)
        for ax, image, title in zip(axes[0], self.images, self.titles):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
            ax.set_title(title)
        return finish(figure, save_path, display)
