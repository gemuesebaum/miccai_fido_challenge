"""Figures of the challenge data: scenarios, the OCT volume and the annotations."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d

from fido_pipeline import demo_data as du

from ._base import class_legend, finish, image_axes


class ScenarioOverview:
    """The ten scenarios: frame counts, instruments and the first fundus image of each."""

    def __init__(self, scenarios: Sequence[str] = du.SCENARIOS) -> None:
        self.first_frames = [du.Frame(scenario, du.frame_ids(scenario)[0]) for scenario in scenarios]
        self.frame_counts = {scenario: len(du.frame_ids(scenario)) for scenario in scenarios}

    def table(self) -> None:
        print(f"{'scenario':<13}{'frames':>7}   instruments")
        for frame in self.first_frames:
            print(f"{frame.scenario:<13}{self.frame_counts[frame.scenario]:>7}   {', '.join(frame.tools)}")
        print(f"{'total':<13}{sum(self.frame_counts.values()):>7}")

    def show(self, *, columns: int = 5, panel_size: tuple[float, float] = (3.4, 4.0), save_path=None,
             display: bool = True):
        rows = -(-len(self.first_frames) // columns)
        figure, axes = image_axes(rows, columns, panel_size)
        for ax, frame in zip(axes.flat, self.first_frames):
            ax.imshow(frame.fundus)
            ax.set_title(f"{frame.scenario}\n{', '.join(frame.tools)}", fontsize=10)
        figure.suptitle("Color fundus image of the first frame of every scenario", fontsize=13)
        return finish(figure, save_path, display)


class OCTVolumeVisualizer:
    """The OCT volume as a cube: first B-scan in front, last A-scans at the side, top depth slice on top."""

    def __init__(self, volume: np.ndarray, *, step: int = 4) -> None:
        volume = np.asarray(volume, dtype=np.float32)
        self.shape = volume.shape   # (B-scans, depth, A-scans)
        self.front = du.normalise(volume[0, ::step, ::step])
        self.side = du.normalise(volume[::2, ::step, -1].T)
        self.top = du.normalise(volume[:, 0, ::step])

    def show(self, *, projection: np.ndarray | None = None, aggregation: str = "mean",
             fundus: np.ndarray | None = None, arrow_colour: str = "orange",
             figure_size: tuple[float, float] | None = None, save_path=None, display: bool = True):
        """The cube alone, or with ``projection`` given: the cube, an arrow along depth and the projection.

        ``fundus`` adds the color fundus image of the same frame as a first panel.
        """
        if projection is None:
            figure = plt.figure(figsize=figure_size or (9, 8))
            self._cube(figure.add_subplot(projection="3d"))
            return finish(figure, save_path, display)

        panels = 2 if fundus is None else 3
        figure = plt.figure(figsize=figure_size or (16 if fundus is None else 21, 7))
        grid = figure.add_gridspec(1, panels, width_ratios=[1.2, 1] if fundus is None else [1, 1.2, 1])
        if fundus is not None:
            ax_fundus = figure.add_subplot(grid[0])
            ax_fundus.imshow(fundus)
            ax_fundus.set_title("color fundus image (microscope)")
            ax_fundus.axis("off")
        ax = figure.add_subplot(grid[panels - 2], projection="3d")

        self._cube(ax)
        figure.canvas.draw()   # fixes the 3D projection so the arrow can be placed in 2D on top of the cube
        on_screen = lambda x, y, z: proj3d.proj_transform(x, y, z, ax.get_proj())[:2]
        ax.annotate("", xy=on_screen(-0.25, 0, 0.05), xytext=on_screen(-0.25, 0, 0.95),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.8,head_length=1.2", color=arrow_colour, linewidth=6))
        ax.annotate(aggregation, xy=on_screen(-0.25, 0, 0.5), xytext=(-12, 0), textcoords="offset points",
                    ha="right", va="center", color="dark" + arrow_colour, fontsize=15, fontweight="bold",
                    annotation_clip=False)
        ax_projection = figure.add_subplot(grid[panels - 1])
        ax_projection.imshow(projection, cmap="gray")
        ax_projection.set_title(f"{aggregation} projection (en-face)")
        ax_projection.axis("off")
        if fundus is not None:   # a 3D title would float above the cube: align it with the image titles
            cube, image = ax.get_position(), ax_fundus.get_position()
            figure.text((cube.x0 + cube.x1) / 2, image.y1 + 0.015, "iOCT volume", ha="center", va="bottom",
                        fontsize=plt.rcParams["axes.titlesize"] if isinstance(plt.rcParams["axes.titlesize"], float)
                        else 12)
        return finish(figure, save_path, display)

    def _cube(self, ax) -> None:
        gray = lambda image: np.dstack([image] * 3)
        X, Z = np.meshgrid(np.linspace(0, 1, self.front.shape[1]), np.linspace(1, 0, self.front.shape[0]))
        ax.plot_surface(X, np.zeros_like(X), Z, facecolors=gray(self.front), rstride=1, cstride=1, shade=False)
        Y, Z = np.meshgrid(np.linspace(0, 1, self.side.shape[1]), np.linspace(1, 0, self.side.shape[0]))
        ax.plot_surface(np.ones_like(Y), Y, Z, facecolors=gray(self.side), rstride=1, cstride=1, shade=False)
        X, Y = np.meshgrid(np.linspace(0, 1, self.top.shape[1]), np.linspace(0, 1, self.top.shape[0]))
        ax.plot_surface(X, Y, np.ones_like(X), facecolors=gray(self.top), rstride=1, cstride=1, shade=False)
        ax.text(0.5, -0.14, -0.06, "A-scans (512)", ha="center")
        ax.text(1.14, 0.5, -0.06, "B-scans (128)", ha="center")
        ax.text(-0.1, -0.02, 0.5, "depth (512)", ha="center", zdir="z")
        ax.set_box_aspect((1, 1, 0.8))   # 50 mm field, 40 mm depth
        ax.view_init(elev=24, azim=-58)
        ax.set_axis_off()


class AnnotationVisualizer:
    """Images of some frames next to their annotations."""

    def __init__(self, frames: Sequence[du.Frame]) -> None:
        self.frames = list(frames)

    def show_fundus(self, *, show_keypoints: bool = True, legend_location: str = "upper right",
                    panel_size: tuple[float, float] = (6.5, 6.6), save_path=None, display: bool = True):
        """Clean fundus image left, all challenge annotations right (masks, tool tips, forceps joint)."""
        figure, axes = image_axes(len(self.frames), 2, panel_size)
        for frame, (left, right) in zip(self.frames, axes):
            left.imshow(frame.fundus)
            right.imshow(frame.annotation)
            if show_keypoints:
                self._keypoints(right, frame)
            left.set_title(f"{frame.name}: color fundus image")
            right.set_title("all annotations")
        handles = [Patch(color=np.array(colour) / 255, label=label) for label, colour in du.MASK_CLASSES.values()]
        if show_keypoints:
            handles += [
                Line2D([], [], marker="o", markersize=12, color="white", markerfacecolor="none", linestyle="",
                       label="tool tip"),
                Line2D([], [], marker="s", markersize=10, color="white", markerfacecolor="none", linestyle="",
                       label="forceps joint (neck)"),
            ]
        legend = axes[0, 1].legend(handles=handles, loc=legend_location, framealpha=0.9, fontsize=9)
        for text in legend.get_texts():
            text.set_color("black")
        return finish(figure, save_path, display)

    def show_oct(self, *, legend_location: str = "upper right", panel_size: tuple[float, float] = (6.5, 6.6),
                 save_path=None, display: bool = True):
        """En-face left, the challenge's OCT labels right (the ILM drawn as a dark background)."""
        figure, axes = image_axes(len(self.frames), 2, panel_size)
        for frame, (left, right) in zip(self.frames, axes):
            left.imshow(frame.enface, cmap="gray")
            right.imshow(self._oct_labels(frame, ilm_as_background=True))
            left.set_title(f"{frame.name}: OCT en-face")
            right.set_title("OCT labels (128 × 512, stretched)")
        handles = [Patch(color=np.array(du.CLASS_COLOURS[name]) / 255, label=label) for name, label in
                   [("ilm", "ILM (retina surface)"), ("vessels", "vessels"), ("forceps", "forceps"),
                    ("endoilluminator", "endoilluminator"), ("cannula", "cannula")]]
        axes[0, 1].legend(handles=handles, loc=legend_location, framealpha=0.9, fontsize=9)
        return finish(figure, save_path, display)

    def show_training_labels(self, *, legend_location: str = "lower left",
                             panel_size: tuple[float, float] = (4.5, 4.8), save_path=None, display: bool = True):
        """Our five-class training targets of both modalities next to their images."""
        figure, axes = image_axes(len(self.frames), 4, panel_size)
        for frame, row in zip(self.frames, axes):
            images = (frame.fundus, du.colour_mask(frame.training_labels["fundus"]), frame.enface,
                      self._oct_labels(frame, ilm_as_background=False))
            titles = ("fundus image", "fundus labels", "OCT en-face", "OCT labels (128 × 512, stretched)")
            for ax, image, title in zip(row, images, titles):
                ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
                ax.set_title(f"{frame.name}: {title}", fontsize=10)
        axes[0, 1].legend(handles=class_legend(), loc=legend_location, fontsize=8, framealpha=0.85)
        return finish(figure, save_path, display)

    @staticmethod
    def _oct_labels(frame: du.Frame, ilm_as_background: bool) -> np.ndarray:
        masks = frame.training_labels["oct"]   # class order of du.CLASS_NAMES
        if ilm_as_background:   # like the fundus annotation: ILM everywhere except the spot
            canvas = np.zeros((*masks.shape[1:], 3), dtype=np.uint8)
            canvas[~masks[1]] = du.CLASS_COLOURS["ilm"]
            for index in (0, 2, 3, 4):
                canvas[masks[index]] = du.CLASS_COLOURS[du.CLASS_NAMES[index]]
        else:
            canvas = du.colour_mask(masks)
        return cv2.resize(canvas, (du.ENFACE_SIZE, du.ENFACE_SIZE), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _keypoints(ax, frame: du.Frame) -> None:
        for points in frame.keypoints.values():
            for name, (x, y) in points.items():
                if "Start" in name or not (0 <= x < du.FUNDUS_SIZE and 0 <= y < du.FUNDUS_SIZE):
                    continue
                if "Joint" in name:
                    ax.scatter(x, y, s=150, marker="s", facecolors="none", edgecolors="white", linewidths=2)
                else:
                    ax.scatter(x, y, s=420, facecolors="none", edgecolors="white", linewidths=1.8)
        ax.set_xlim(0, du.FUNDUS_SIZE)
        ax.set_ylim(du.FUNDUS_SIZE, 0)


class ProjectionVisualizer:
    """The three OCT projections that the OCT models take as input."""

    def __init__(self, frame: du.Frame) -> None:
        self.frame = frame

    def show(self, *, projections: Sequence[str] = ("mean", "std", "max"),
             panel_size: tuple[float, float] = (5.0, 5.4), save_path=None, display: bool = True):
        figure, axes = image_axes(1, len(projections), panel_size)
        for ax, name in zip(axes[0], projections):
            image = cv2.resize(self.frame.projections[name], (du.ENFACE_SIZE, du.ENFACE_SIZE))
            ax.imshow(du.normalise(image), cmap="gray")
            ax.set_title(f"{name} over depth")
        return finish(figure, save_path, display)
