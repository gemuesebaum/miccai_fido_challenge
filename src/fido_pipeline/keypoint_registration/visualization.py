"""Plotting functions consuming a ``PipelineResult`` (and the ``FidoCase`` it
came from) -- the same plots built ad hoc in notebook 40, now reusable
across any case/configuration without re-deriving anything by hand.

Deliberately plain functions, not a class -- a ``PipelineResult`` already
carries every intermediate value these need; there is no additional state
worth wrapping.
"""

from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .results import PipelineResult

PRED_STYLE = {"tip": ("o", "#4d8dff", 16), "junction": ("s", "#15a38a", 14)}


def _warp(mask: np.ndarray, homography: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    height, width = output_shape
    return cv2.warpPerspective(mask.astype(np.uint8), homography, (width, height), flags=cv2.INTER_NEAREST) > 0


def _modality_or_none(result: PipelineResult, modality: str):
    modality_result = getattr(result, modality)
    if modality_result is None:
        print(f"{result.case_id}: {modality} branch failed ({result.failure_reason}) -- nothing to plot")
    return modality_result


def plot_segmentation(case, result: PipelineResult, modality: str) -> None:
    modality_result = _modality_or_none(result, modality)
    if modality_result is None:
        return
    native_mask = modality_result.diagnostics.get("native_mask", modality_result.tool_mask)
    if modality == "cf":
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        axes[0].imshow(case.microscope_image); axes[0].set_title(f"{case.case_id}\nCF image"); axes[0].axis("off")
        axes[1].imshow(native_mask, cmap="gray")
        axes[1].set_title(f"CF {result.tool_name} mask (native)"); axes[1].axis("off")
    else:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.imshow(native_mask, cmap="gray")
        ax.set_title(f"{case.case_id} · OCT {result.tool_name} mask (native)")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_keypoint_heatmap(case, result: PipelineResult, modality: str, channel: str = "tip") -> None:
    modality_result = _modality_or_none(result, modality)
    if modality_result is None:
        return
    keypoints = modality_result.keypoints
    channel_index = keypoints.channel_names.index(channel)
    heatmap = keypoints.heatmap[channel_index]
    background = case.microscope_image if modality == "cf" else modality_result.diagnostics.get(
        "native_mask", modality_result.tool_mask,
    )
    fig, ax = plt.subplots(figsize=(8, 8) if modality == "cf" else (10, 3))
    ax.imshow(background, cmap=None if modality == "cf" else "gray")
    ax.imshow(heatmap, cmap="magma", alpha=0.5, vmin=0, vmax=max(float(heatmap.max()), 1e-6))

    tip = modality_result.tip
    if tip.source_channel == channel and (tip.success or tip.excluded_candidates):
        # A multi-candidate resolution policy ran on this channel (e.g.
        # HighestConfidenceTipDefiner) -- show exactly what it chose vs.
        # excluded, not just the winner.
        if tip.success:
            ax.plot(
                *tip.source_candidate, "o", color="#39ff14", markersize=16,
                markerfacecolor="none", markeredgewidth=3, label="chosen",
            )
        for candidate in tip.excluded_candidates:
            ax.plot(*candidate, "x", color="#ff3b3b", markersize=14, markeredgewidth=3, label="excluded (lower confidence)")
    else:
        marker, color, size = PRED_STYLE.get(channel, ("o", "#4d8dff", 14))
        for point in keypoints.candidate_points(channel):
            ax.plot(*point, marker, color=color, markersize=size, markerfacecolor="none", markeredgewidth=2, label="candidate")

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper right", fontsize=8)
    ax.set_title(f"{case.case_id} · {modality} {channel} heatmap (presence={keypoints.presence[channel_index]:.2f})")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def _draw_ray(ax, result: PipelineResult, modality: str, ray_length: float) -> None:
    """Draws the mask + skeleton + walked path + ray when tip definition
    succeeded; when it didn't (``modality_result.ray is None``), draws the
    mask plus every raw keypoint candidate instead -- a failure is exactly
    what's worth seeing here, not a blank panel."""
    modality_result = getattr(result, modality)
    mask, ray, tip_result = modality_result.tool_mask, modality_result.ray, modality_result.tip
    overlay = np.zeros((*mask.shape, 3), dtype=np.uint8)
    overlay[mask] = (60, 60, 60)
    if ray is not None:
        overlay[ray.skeleton] = (255, 210, 0)
    ax.imshow(overlay)

    if ray is not None:
        tip = tip_result.point
        if len(ray.path):
            # Markers, not a connected line: the radius/PCA-based ray
            # estimators fit an unordered point-cloud neighborhood, not an
            # ordered walk, so a connecting line would be misleading either way.
            ax.plot(ray.path[:, 0], ray.path[:, 1], ".", color="#00ffa2", markersize=4, label=f"ray-fit pixels ({len(ray.path)})")
        ray_start = tip - ray.direction * ray_length
        ray_end = tip + ray.direction * ray_length
        ax.plot(*zip(ray_start, ray_end), "--", color="#00d0ff", linewidth=2, label="ray")
        for excluded in tip_result.excluded_candidates:
            ax.plot(*excluded, "x", color="#ff3b3b", markersize=12, markeredgewidth=2, label="excluded candidate")
        ax.plot(*tip, "o", color="#4d8dff", markersize=12, markerfacecolor="none", markeredgewidth=2, label="chosen tip")
        title = f"{result.case_id} · {modality} · mask + skeleton + local-walk ray"
    else:
        channel = tip_result.source_channel or "tip"
        candidates = modality_result.keypoints.candidate_points(channel)
        for index, candidate in enumerate(candidates):
            ax.plot(
                *candidate, "o", color="#ff3b3b", markersize=14, markerfacecolor="none", markeredgewidth=2,
                label="raw candidate" if index == 0 else None,
            )
            ax.annotate(str(index + 1), candidate, xytext=(6, 6), textcoords="offset points", color="#ff3b3b", fontweight="bold")
        title = f"{result.case_id} · {modality} · FAILED ({tip_result.reason}, {len(candidates)} candidates)"
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)
    ax.axis("off")


def plot_ray(result: PipelineResult, modality: str, ray_length: float = 60.0) -> None:
    modality_result = _modality_or_none(result, modality)
    if modality_result is None:
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_ray(ax, result, modality, ray_length)
    plt.tight_layout()
    plt.show()


def plot_ray_pair(result: PipelineResult, ray_length: tuple[float, float] = (60.0, 60.0)) -> None:
    """CF and OCT ray plots side by side in one figure -- same content as
    two separate ``plot_ray(...)`` calls, just paired for a quick glance
    across many cases in a batch check. Shows whichever side(s) actually
    ran even when the other failed (or this case's tip definition failed
    on one/both sides) -- see ``_draw_ray``."""
    if result.cf is None or result.oct is None:
        print(f"{result.case_id}: pipeline failed ({result.failure_reason}) -- nothing to plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    _draw_ray(axes[0], result, "cf", ray_length[0])
    _draw_ray(axes[1], result, "oct", ray_length[1])
    plt.tight_layout()
    plt.show()


def plot_scale_score_curve(result: PipelineResult) -> None:
    if result.fit is None:
        print(f"{result.case_id}: pipeline failed ({result.failure_reason}) -- nothing to plot")
        return
    fit = result.fit
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(fit.scale_grid, fit.scale_score_grid, color="#ff8a00")
    axes[0].axvline(fit.scale, color="#ff3b3b", linestyle="--", label=f"best scale={fit.scale:.2f}")
    axes[0].set(xscale="log", xlabel="scale (log)", ylabel="score", title=f"{result.case_id} · registration score vs. scale")
    axes[0].legend(); axes[0].grid(alpha=0.2)

    warped = _warp(result.oct.tool_mask, fit.homography, result.cf.tool_mask.shape)
    overlay = np.zeros((*result.cf.tool_mask.shape, 3), dtype=np.uint8)
    overlay[..., 0] = result.cf.tool_mask.astype(np.uint8) * 255
    overlay[..., 1] = warped.astype(np.uint8) * 255
    axes[1].imshow(overlay)
    axes[1].plot(*result.cf.tip.point, "*", color="white", markersize=16)
    axes[1].set_title(
        f"scale={fit.scale:.2f}, shift={fit.anchor_shift_px:+.1f}px, "
        f"rotation={fit.rotation_offset_deg:+.1f}deg · red=CF, green=warped OCT"
    )
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def plot_anchor_slide_curve(result: PipelineResult) -> None:
    if result.fit is None or result.fit.shift_grid is None:
        print(f"{result.case_id}: anchor sliding was disabled (or the pipeline failed) -- nothing to plot")
        return
    fit = result.fit
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fit.shift_grid, fit.shift_score_grid, color="#7656ff")
    ax.axvline(fit.anchor_shift_px, color="#ff3b3b", linestyle="--", label=f"optimum t={fit.anchor_shift_px:+.1f}px")
    ax.set(xlabel="anchor slide t (px, along ray)", ylabel="best score at that shift", title=f"{result.case_id} · anchor slide")
    ax.legend(); ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


def plot_rotation_curve(result: PipelineResult) -> None:
    if result.fit is None or result.fit.rotation_grid_deg is None:
        print(f"{result.case_id}: rotation wiggle was disabled (or the pipeline failed) -- nothing to plot")
        return
    fit = result.fit
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fit.rotation_grid_deg, fit.rotation_score_grid, color="#00a8ff")
    ax.axvline(
        fit.rotation_offset_deg, color="#ff3b3b", linestyle="--",
        label=f"optimum rotation offset={fit.rotation_offset_deg:+.1f}deg",
    )
    ax.set(
        xlabel="rotation offset (deg, around axis-derived angle)", ylabel="best score at that offset",
        title=f"{result.case_id} · rotation wiggle",
    )
    ax.legend(); ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


def plot_gt_vs_predicted_square(case, result: PipelineResult) -> None:
    if result.ground_truth_evaluation is None:
        print(f"{result.case_id}: no ground-truth evaluation available -- nothing to plot")
        return
    evaluation = result.ground_truth_evaluation
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(case.microscope_image)

    def draw_square(points: np.ndarray, color: str, label: str) -> None:
        closed = np.vstack([points, points[:1]])
        ax.plot(closed[:, 0], closed[:, 1], "-o", color=color, label=label)

    draw_square(evaluation.reference_points, "#39ff14", "GT square")
    draw_square(evaluation.predicted_points, "#ff3bd4", f"predicted (err={evaluation.mean_corner_error_px:.1f}px)")
    for gt_point, predicted_point in zip(evaluation.reference_points, evaluation.predicted_points):
        ax.plot(*zip(gt_point, predicted_point), "--", color="white", linewidth=1)
    ax.legend(loc="upper right")
    ax.set_title(f"{case.case_id} · GT vs. predicted square · mean corner error={evaluation.mean_corner_error_px:.1f}px")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


_COMPARISON_COLORS = ("#ff3bd4", "#00a8ff", "#ffa500", "#a020f0")


def plot_gt_vs_multiple_predicted_squares(case, ground_truth_evaluation, predicted) -> None:
    """Like ``plot_gt_vs_predicted_square``, but overlays several predicted
    squares -- each its own ``HomographyEvaluationResult`` -- against one
    shared GT square, e.g. comparing grid-search-only vs. gradient-refined.
    ``predicted``: sequence of ``(label, evaluation)`` pairs."""
    if ground_truth_evaluation is None:
        print(f"{case.case_id}: no ground-truth evaluation available -- nothing to plot")
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(case.microscope_image)

    def draw_square(points: np.ndarray, color: str, label: str) -> None:
        closed = np.vstack([points, points[:1]])
        ax.plot(closed[:, 0], closed[:, 1], "-o", color=color, label=label)

    draw_square(ground_truth_evaluation.reference_points, "#39ff14", "GT square")
    for (label, evaluation), color in zip(predicted, _COMPARISON_COLORS):
        draw_square(evaluation.predicted_points, color, f"{label} (err={evaluation.mean_corner_error_px:.1f}px)")
    ax.legend(loc="upper right")
    ax.set_title(f"{case.case_id} · GT vs. predicted squares")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_all(case, result: PipelineResult) -> None:
    if not result.success:
        print(f"{result.case_id}: pipeline failed ({result.failure_reason})")
    for modality in ("cf", "oct"):
        plot_segmentation(case, result, modality)
        plot_keypoint_heatmap(case, result, modality)
        plot_ray(result, modality)
    plot_scale_score_curve(result)
    plot_anchor_slide_curve(result)
    plot_rotation_curve(result)
    plot_gt_vs_predicted_square(case, result)
