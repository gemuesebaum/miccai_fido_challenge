"""Standalone, configurable visualization of FIDO match results."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from numpy.typing import NDArray

from fido_pipeline.matching import MatchResult

SelectionMethod = Literal["quality", "spatial", "fps", "random", "all"]
ColorMethod = Literal["correspondence", "confidence", "uniform"]


class CorrespondenceVisualizer:
    """Side-by-side correspondence viewer with explicit selection and styling.

    Images and, optionally, matches are supplied once. Every visualization
    choice remains an IDE-visible keyword on :meth:`show`.
    """

    def __init__(
        self,
        fixed_image: NDArray[np.generic],
        moving_image: NDArray[np.generic],
        matches: MatchResult | None = None,
    ) -> None:
        self.fixed_image = np.asarray(fixed_image)
        self.moving_image = np.asarray(moving_image)
        self.matches = matches
        if self.fixed_image.ndim not in (2, 3) or self.moving_image.ndim not in (2, 3):
            raise ValueError("images must be H×W or H×W×C arrays")

    def show(
        self,
        matches: MatchResult | None = None,
        *,
        count: int | None = 100,
        selection: SelectionMethod = "quality",
        confidence_threshold: float | None = None,
        point_size: float = 28.0,
        show_lines: bool = True,
        line_width: float = 0.7,
        show_labels: bool = False,
        color_by: ColorMethod = "correspondence",
        color_by_correspondence: bool | None = None,
        color_by_confidence: bool | None = None,
        colormap: str = "turbo",
        confidence_range: tuple[float, float] = (0.0, 1.0),
        uniform_color: str = "#00D1FF",
        alpha: float = 0.8,
        seed: int = 0,
        figure_size: tuple[float, float] = (15.0, 7.0),
        fixed_title: str = "Microscope",
        moving_title: str = "En-face OCT",
        fixed_region: tuple[int, int, int, int] | None = None,
        show_selection_in_title: bool = True,
        save_path: str | Path | None = None,
        display: bool = True,
    ) -> Figure | None:
        """Plot a selected match subset on two panels.

        ``quality`` returns the highest confidences; ``spatial`` balances a
        grid; and ``fps`` performs farthest-point sampling in the joint,
        image-size-normalized fixed/moving coordinate space.

        ``fixed_region`` (x0, y0, x1, y1) shows only that window of the fixed
        image, enlarged to the panel, and draws only matches that fall inside it.
        The figure is returned when ``display`` is false; once displayed it is
        not returned, so a notebook does not render it twice.
        """
        result = matches or self.matches
        if result is None:
            raise ValueError("matches must be passed to the constructor or show()")
        if count is not None and count <= 0:
            raise ValueError("count must be positive or None")
        if point_size <= 0 or line_width <= 0:
            raise ValueError("point_size and line_width must be positive")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if confidence_threshold is not None and not np.isfinite(confidence_threshold):
            raise ValueError("confidence_threshold must be finite or None")
        color_by = self._resolve_color_mode(
            color_by, color_by_correspondence, color_by_confidence
        )

        indices = self.select_indices(
            result,
            count=count,
            selection=selection,
            confidence_threshold=confidence_threshold,
            seed=seed,
        )
        fixed_image = self.fixed_image
        if fixed_region is not None:
            x0, y0, x1, y1 = fixed_region
            inside = np.all((result.points_fixed[indices] >= (x0, y0)) & (result.points_fixed[indices] < (x1, y1)), axis=1)
            indices = indices[inside]
            fixed_image = fixed_image[y0:y1, x0:x1]
        fixed = result.points_fixed[indices] - (0 if fixed_region is None else np.array(fixed_region[:2]))
        moving = result.points_moving[indices]
        confidence = result.confidence[indices]
        colors, mappable = self._colors(
            indices, confidence, color_by, colormap, confidence_range, uniform_color
        )

        figure, axes = plt.subplots(1, 2, figsize=figure_size, squeeze=False)
        left, right = axes[0]
        self._panel(left, fixed_image, fixed, indices, colors, point_size, show_labels)
        self._panel(right, self.moving_image, moving, indices, colors, point_size, show_labels)
        left.set_title(f"{fixed_title} · {len(indices)}/{len(result.confidence)}")
        right.set_title(f"{moving_title} · {selection}" if show_selection_in_title else moving_title)
        if show_lines:
            for point_fixed, point_moving, color in zip(fixed, moving, colors, strict=True):
                figure.add_artist(ConnectionPatch(
                    xyA=point_fixed, xyB=point_moving,
                    coordsA=left.transData, coordsB=right.transData,
                    color=color, linewidth=line_width, alpha=alpha, zorder=2,
                ))
        if mappable is not None:
            colorbar = figure.colorbar(mappable, ax=[left, right], fraction=0.025, pad=0.02)
            colorbar.set_label("Match confidence")
        else:
            figure.tight_layout()
        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=180, bbox_inches="tight")
        if display:
            plt.show()
            return None
        return figure

    def select_indices(
        self,
        matches: MatchResult | None = None,
        *,
        count: int | None,
        selection: SelectionMethod,
        confidence_threshold: float | None = None,
        seed: int = 0,
    ) -> NDArray[np.int64]:
        result = matches or self.matches
        if result is None:
            raise ValueError("matches are required")
        fixed = np.asarray(result.points_fixed, dtype=np.float64)
        moving = np.asarray(result.points_moving, dtype=np.float64)
        confidence = np.asarray(result.confidence, dtype=np.float64).reshape(-1)
        valid = np.isfinite(fixed).all(axis=1) & np.isfinite(moving).all(axis=1) & np.isfinite(confidence)
        if confidence_threshold is not None:
            valid &= confidence >= confidence_threshold
        candidates = np.flatnonzero(valid).astype(np.int64)
        maximum = len(candidates) if count is None else min(count, len(candidates))
        if maximum == 0:
            return candidates
        if selection == "all":
            return candidates[:maximum]
        if selection == "quality":
            order = np.argsort(-confidence[candidates], kind="stable")
            return candidates[order[:maximum]]
        if selection == "random":
            return np.random.default_rng(seed).choice(candidates, maximum, replace=False)
        joint = self._joint_normalized(fixed[candidates], moving[candidates])
        if selection == "fps":
            local = self._fps(joint, maximum, int(np.argmax(confidence[candidates])))
            return candidates[local]
        if selection == "spatial":
            grid = max(1, int(np.ceil(np.sqrt(maximum))))
            xy = joint[:, :2]
            cells = np.clip((xy * grid).astype(int), 0, grid - 1)
            cell_ids = cells[:, 1] * grid + cells[:, 0]
            groups = []
            for cell in range(grid * grid):
                local = np.flatnonzero(cell_ids == cell)
                if len(local):
                    local = local[np.argsort(-confidence[candidates[local]], kind="stable")]
                    groups.append(local)
            selected: list[int] = []
            depth = 0
            while len(selected) < maximum and groups:
                added = False
                for group in groups:
                    if depth < len(group):
                        selected.append(int(group[depth]))
                        added = True
                        if len(selected) == maximum:
                            break
                if not added:
                    break
                depth += 1
            return candidates[np.asarray(selected, dtype=np.int64)]
        raise ValueError("selection must be quality, spatial, fps, random, or all")

    def _joint_normalized(self, fixed: NDArray, moving: NDArray) -> NDArray:
        fixed_scale = np.array([self.fixed_image.shape[1], self.fixed_image.shape[0]], float)
        moving_scale = np.array([self.moving_image.shape[1], self.moving_image.shape[0]], float)
        return np.concatenate((fixed / fixed_scale, moving / moving_scale), axis=1)

    @staticmethod
    def _fps(points: NDArray, count: int, first: int) -> NDArray[np.int64]:
        selected = np.empty(count, dtype=np.int64)
        selected[0] = first
        minimum = np.sum((points - points[first]) ** 2, axis=1)
        minimum[first] = -np.inf
        for index in range(1, count):
            selected[index] = int(np.argmax(minimum))
            distance = np.sum((points - points[selected[index]]) ** 2, axis=1)
            minimum = np.minimum(minimum, distance)
            minimum[selected[: index + 1]] = -np.inf
        return selected

    @staticmethod
    def _resolve_color_mode(mode, by_correspondence, by_confidence) -> ColorMethod:
        if by_correspondence is True and by_confidence is True:
            raise ValueError("color_by_correspondence and color_by_confidence cannot both be true")
        if by_confidence is True:
            return "confidence"
        if by_correspondence is True:
            return "correspondence"
        return mode

    @staticmethod
    def _colors(indices, confidence, mode, cmap, confidence_range, uniform_color):
        vmin, vmax = confidence_range
        if vmax <= vmin:
            raise ValueError("confidence_range must be increasing")
        if mode == "confidence":
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
            mapping = ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap))
            return mapping.to_rgba(confidence), mapping
        if mode == "correspondence":
            values = (indices * 0.6180339887498949) % 1.0
            return plt.get_cmap(cmap)(values), None
        if mode == "uniform":
            return np.asarray([uniform_color] * len(indices)), None
        raise ValueError("color_by must be correspondence, confidence, or uniform")

    @staticmethod
    def _panel(axis, image, points, indices, colors, point_size, labels):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        if len(points):
            axis.scatter(points[:, 0], points[:, 1], s=point_size, facecolors="none", edgecolors=colors, linewidths=1.5, zorder=3)
            if labels:
                for point, index, color in zip(points, indices, colors, strict=True):
                    axis.annotate(str(index), point, xytext=(4, 4), textcoords="offset points", color=color, fontsize=7)
        axis.axis("off")
