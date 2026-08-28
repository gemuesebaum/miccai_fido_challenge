from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from fido_pipeline.enface.baseclass import EnfaceResult


def _displayable(image: NDArray[np.generic]) -> NDArray[np.generic]:
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] == 1:
        return array[..., 0]
    return array


def plot_image_grid(
    images: Sequence[NDArray[np.generic]],
    titles: Sequence[str] | None = None,
    *,
    columns: int = 3,
    cmap: str = "gray",
    figure_title: str | None = None,
    figsize_per_panel: tuple[float, float] = (4.0, 4.0),
) -> Figure:
    if not images:
        raise ValueError("images must not be empty")
    if columns < 1:
        raise ValueError("columns must be positive")
    if titles is not None and len(titles) != len(images):
        raise ValueError("titles and images must have equal length")
    rows = ceil(len(images) / columns)
    figure, axes = plt.subplots(
        rows, columns, squeeze=False,
        figsize=(columns * figsize_per_panel[0], rows * figsize_per_panel[1]),
    )
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= len(images):
            continue
        image = _displayable(images[index])
        axis.imshow(image, cmap=cmap if image.ndim == 2 else None)
        if titles is not None:
            axis.set_title(titles[index])
    if figure_title:
        figure.suptitle(figure_title)
    figure.tight_layout()
    return figure


def plot_projection_bank(
    results: Sequence[EnfaceResult],
    *,
    reference: NDArray[np.generic] | None = None,
    columns: int = 3,
) -> Figure:
    images: list[NDArray[np.generic]] = []
    titles: list[str] = []
    if reference is not None:
        images.append(reference)
        titles.append("microscope reference")
    for result in results:
        images.append(result.image)
        depth = result.diagnostics.get("axial_indices", result.diagnostics.get("depth_indices", ""))
        titles.append(f"{result.method}\n{result.runtime_ms:.1f} ms · axial {depth}")
    return plot_image_grid(images, titles, columns=columns, figure_title="Structural en-face projection bank")


def plot_volume_slices(
    volume: NDArray[np.generic],
    *,
    depth_indices: Sequence[int] | None = None,
    columns: int = 4,
) -> Figure:
    if volume.ndim != 3:
        raise ValueError("volume must be D×H×W")
    indices = list(depth_indices or np.linspace(0, volume.shape[0] - 1, 8, dtype=int))
    if any(index < 0 or index >= volume.shape[0] for index in indices):
        raise IndexError("depth index outside volume")
    return plot_image_grid(
        [volume[index] for index in indices],
        [f"depth {index}" for index in indices],
        columns=columns,
        figure_title=f"OCT volume slices · shape {tuple(volume.shape)}",
    )


def overlay_images(
    fixed: NDArray[np.generic], moving: NDArray[np.generic], *, alpha: float = 0.5
) -> NDArray[np.float32]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    fixed_rgb = _as_rgb_float(fixed)
    moving_rgb = _as_rgb_float(moving)
    if fixed_rgb.shape[:2] != moving_rgb.shape[:2]:
        moving_rgb = cv2.resize(moving_rgb, (fixed_rgb.shape[1], fixed_rgb.shape[0]))
    return ((1 - alpha) * fixed_rgb + alpha * moving_rgb).astype(np.float32)


def checkerboard(
    fixed: NDArray[np.generic], moving: NDArray[np.generic], *, tiles: int = 8
) -> NDArray[np.float32]:
    if tiles < 2:
        raise ValueError("tiles must be >= 2")
    a = _as_rgb_float(fixed)
    b = _as_rgb_float(moving)
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    yy, xx = np.indices(a.shape[:2])
    tile_h = max(1, ceil(a.shape[0] / tiles))
    tile_w = max(1, ceil(a.shape[1] / tiles))
    mask = ((yy // tile_h + xx // tile_w) % 2).astype(bool)
    return np.where(mask[..., None], a, b).astype(np.float32)


def draw_matches(
    fixed: NDArray[np.generic],
    moving: NDArray[np.generic],
    points_fixed: NDArray[np.generic],
    points_moving: NDArray[np.generic],
    *,
    max_matches: int = 200,
) -> Figure:
    if points_fixed.shape != points_moving.shape or points_fixed.ndim != 2 or points_fixed.shape[1] != 2:
        raise ValueError("point arrays must both be N×2")
    left, right = _as_rgb_float(fixed), _as_rgb_float(moving)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.float32)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] :] = right
    figure, axis = plt.subplots(figsize=(14, 7))
    axis.imshow(canvas)
    axis.axis("off")
    count = min(len(points_fixed), max_matches)
    colors = plt.cm.turbo(np.linspace(0, 1, max(count, 1)))
    for p_fixed, p_moving, color in zip(points_fixed[:count], points_moving[:count], colors):
        axis.plot(
            [p_fixed[0], p_moving[0] + left.shape[1]],
            [p_fixed[1], p_moving[1]],
            color=color, linewidth=0.7, alpha=0.7,
        )
    axis.set_title(f"Correspondences · showing {count}/{len(points_fixed)}")
    figure.tight_layout()
    return figure


def plot_runtime_breakdown(timings_ms: Mapping[str, float]) -> Figure:
    if not timings_ms:
        raise ValueError("timings_ms must not be empty")
    figure, axis = plt.subplots(figsize=(8, max(3, len(timings_ms) * 0.45)))
    names = list(timings_ms)
    values = [timings_ms[name] for name in names]
    axis.barh(names, values)
    axis.set_xlabel("Runtime (ms)")
    axis.set_title(f"Runtime breakdown · total {sum(values):.1f} ms")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    return figure


def _as_rgb_float(image: NDArray[np.generic]) -> NDArray[np.float32]:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"unsupported image shape {array.shape}")
    array = array[..., :3].astype(np.float32)
    if array.max(initial=0) > 1:
        array /= 255.0
    return np.clip(array, 0, 1)
