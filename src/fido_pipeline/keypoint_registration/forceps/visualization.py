"""Ordered forceps inspection before any derived geometry is plotted."""

import matplotlib.pyplot as plt
import numpy as np


def plot_predictions(precomputed, *, annotated=None):
    """First plain masks, then raw predicted tips/junctions on those masks.

    OCT annotations are transformed from native coordinates to the displayed
    resized/flipped mask. No derived anchor replaces a model prediction here.
    """
    for annotated in ((False, True) if annotated is None else (annotated,)):
        figure, axes = plt.subplots(1, 2, figsize=(16, 7))
        for panel, modality, cached in zip(axes, ("CF", "OCT"), (precomputed.cf, precomputed.oct)):
            panel.imshow(cached.tool_mask, cmap="gray")
            if annotated:
                for channel, marker, color in (("tip", "o", "#4d8dff"), ("junction", "s", "#15a38a")):
                    for index, candidate in enumerate(cached.keypoints.candidate_points(channel)):
                        point = np.asarray(candidate, dtype=float).copy()
                        if modality == "OCT":
                            point *= cached.diagnostics["resample_scale_xy"]
                            point[0] = cached.tool_mask.shape[1] - 1 - point[0]
                        panel.plot(*point, marker, color=color, markersize=12,
                                   markerfacecolor="none", markeredgewidth=2,
                                   label=f"predicted {channel}" if index == 0 else None)
                handles, labels = panel.get_legend_handles_labels()
                if handles:
                    panel.legend(handles, labels)
            stage = "2 · predicted tips and junctions" if annotated else "1 · forceps mask"
            details = ""
            if annotated:
                values = cached.keypoints
                details = "\n" + "\n".join(
                    f"{channel}: presence={values.presence[i]:.3f}, "
                    f"heatmap max={values.heatmap[i].max():.3f}, "
                    f"retained={len(values.candidate_points(channel))}"
                    for i, channel in enumerate(values.channel_names)
                )
                details += "\nfilters: presence ≥ 0.5; peak > 0.1; border exclusion=5 px"
            panel.set_title(f"{modality} · {stage}{details}")
            panel.axis("off")
        figure.suptitle(precomputed.case_id)
        plt.tight_layout()
        plt.show()


def plot_axes(modalities, *, with_tip=False):
    """Show whole-mask PCA, then the selected bilateral correspondences."""
    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    for panel, (modality, info) in zip(axes, modalities.items()):
        mask, tip, ray, diagnostics = info["mask"], info["anchor"], info["axis"], info["diagnostics"]
        panel.imshow(mask, cmap="gray")
        if ray is not None:
            center = ray.path.mean(axis=0)
            ends = np.stack((center - max(mask.shape)*2*ray.direction, center + max(mask.shape)*2*ray.direction))
            panel.plot(ends[:, 0], ends[:, 1], color="#00d0ff", lw=2, label="whole-mask PCA")
            if with_tip and tip.success:
                for i, point in enumerate(diagnostics.get("working_tip_predictions", [])):
                    panel.plot(*point, "o", color="#4d8dff", markerfacecolor="none",
                               label="predicted tips" if i == 0 else None)
                junction = diagnostics.get("working_junction")
                if junction is not None:
                    panel.plot(*junction, "s", color="#15a38a", label="predicted junction")
                if tip.source_channel == "tip_mean":
                    predictions = np.asarray(diagnostics["working_tip_predictions"])
                    panel.plot(predictions[:, 0], predictions[:, 1], "--", color="#4d8dff", label="two-tip segment")
                    panel.annotate("mean of both predicted tips", tip.point, xytext=(8, 8),
                                   textcoords="offset points", color="#ff3bd4")
                if tip.source_channel == "mask_side_mean":
                    sides = np.asarray(diagnostics["mask_side_points"])
                    for i, point in enumerate(sides):
                        panel.plot(*point, "^", color="#ffb000", markersize=11,
                                   label="left/right mask-side tips" if i == 0 else None)
                    if len(sides) == 2:
                        panel.plot(sides[:, 0], sides[:, 1], "--", color="#ffb000", label="side-tip segment")
                    panel.annotate("mean of left/right mask-side tips", tip.point, xytext=(8, 8),
                                   textcoords="offset points", color="#ff3bd4")
                panel.plot(*tip.point, "*", color="#ff3bd4", markersize=17, label=f"fixed correspondence: {tip.source_channel}")
                panel.annotate("", xy=tip.point + ray.direction * max(mask.shape)*.15,
                               xytext=tip.point, arrowprops=dict(arrowstyle="->", color="#ff9b00", lw=2))
                boundary = diagnostics.get("tip_boundary_point")
                if boundary is not None:
                    panel.plot(*boundary, "x", color="#ff9b00", markersize=12,
                               label=f"first hit: {diagnostics['tip_boundary_edge']}")
            panel.legend(loc="upper right", fontsize=8)
        stage = "4 · chosen correspondences" if with_tip else "3 · whole-mask PCA"
        detail = (f"\nstrategy={diagnostics.get('correspondence_strategy', tip.reason)}"
                  f" · direction={diagnostics.get('axis_direction_source', 'unavailable')}") if with_tip else ""
        panel.set_title(f"{modality.upper()} · {stage}{detail}")
        panel.set_xlim(-.5, mask.shape[1]-.5)
        panel.set_ylim(mask.shape[0]-.5, -.5)
        panel.axis("off")
    plt.tight_layout()
    plt.show()


def plot_overlap(result, *, optimized, beta=0.5, ax=None):
    """Compare exact tip/axis alignment at scale 1 against the optimized fit."""
    import cv2

    if not result.success:
        if ax is None:
            print(result.failure_reason)
        else:
            ax.text(.5, .5, result.failure_reason, ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        return
    cf, oct_result = result.cf, result.oct
    if optimized:
        homography = result.fit.homography
    else:
        theta = np.arctan2(cf.ray.direction[1], cf.ray.direction[0]) - np.arctan2(
            oct_result.ray.direction[1], oct_result.ray.direction[0])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        homography = np.eye(3)
        homography[:2, :2] = rotation
        homography[:2, 2] = cf.tip.point - rotation @ oct_result.tip.point
    mask = cf.tool_mask.astype(bool)
    warped = cv2.warpPerspective(oct_result.tool_mask.astype(np.uint8), homography,
                                (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST) > 0
    intersection = np.count_nonzero(mask & warped)
    precision = intersection / max(1, np.count_nonzero(warped))
    recall = intersection / max(1, np.count_nonzero(mask))
    overlay = np.zeros((*mask.shape, 3), dtype=np.uint8)
    overlay[..., 0] = mask * 255
    overlay[..., 1] = warped * 255
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(9, 9))
    panel = ax
    panel.imshow(overlay)
    panel.plot(*cf.tip.point, "*", color="white", markersize=17, label="fixed correspondence")
    stage = "7 · optimized overlap" if optimized else "5 · before optimization: aligned tips and axes, scale=1"
    scale = result.fit.scale if optimized else 1.0
    panel.set_title(f"{stage}\nscale={scale:.4f} · precision={precision:.3f} · recall={recall:.3f}\n"
                    f"weighted score={(1-beta)*precision+beta*recall:.3f} · red=CF · green=OCT · yellow=overlap")
    panel.legend()
    panel.axis("off")
    if standalone:
        plt.tight_layout()
        plt.show()


def plot_anchor_comparison(results, *, optimized=True, beta=0.5):
    """Compare independent fits with identical masks and optimizer settings."""
    figure, axes = plt.subplots(1, len(results), figsize=(9 * len(results), 9), squeeze=False)
    labels = {
        "tip_mean": "Mean of two predicted tips", "mask_extreme": "Tip-most mask point",
        "mask_side_mean": "Mean of left/right tip-most mask points",
    }
    for panel, (strategy, result) in zip(axes[0], results.items()):
        plot_overlap(result, optimized=optimized, beta=beta, ax=panel)
        panel.set_title(f"{labels[strategy]}\n{panel.get_title()}")
    figure.tight_layout()
    plt.show()


def plot_scale_search(result):
    """Scale-only objective profile, with the chosen scale and initial scale."""
    if not result.success:
        print(result.failure_reason)
        return
    _, panel = plt.subplots(figsize=(10, 4))
    panel.plot(result.fit.scale_grid, result.fit.scale_score_grid)
    panel.axvline(1, color="gray", linestyle=":", label="initial scale=1")
    panel.axvline(result.fit.scale, color="#ff3b3b", linestyle="--", label=f"chosen scale={result.fit.scale:.4f}")
    panel.set(xscale="log", xlabel="scale", ylabel="weighted precision/recall score",
              title="6 · scale optimization (search-resolution score)")
    panel.legend()
    panel.grid(alpha=.2)
    plt.tight_layout()
    plt.show()
