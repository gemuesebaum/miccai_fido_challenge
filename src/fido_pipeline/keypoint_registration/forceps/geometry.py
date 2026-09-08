"""Forceps anchors and directed whole-mask axes, in registration working space."""

from dataclasses import replace

import numpy as np

from ..results import ModalityResult, TipResult
from ..tip_definition import ForcepsAnchorDefiner


def boundary_tip_direction(center, direction, shape):
    """Choose the half-ray whose first rectangle intersection is top or left.

    Both rays start at the PCA centre in the displayed working image. If
    both qualify, top always takes precedence over left.
    Never label an intersection with an extended edge outside the image as
    a boundary hit.
    """
    height, width = shape
    choices = []
    for sign in (1, -1):
        ray = sign * np.asarray(direction, dtype=float)
        hits = []
        for axis, limit, low, high in ((0, width - 1, "left", "right"),
                                        (1, height - 1, "top", "bottom")):
            velocity = ray[axis]
            if abs(velocity) <= 1e-12:
                continue
            edge = high if velocity > 0 else low
            distance = ((limit if velocity > 0 else 0) - center[axis]) / velocity
            hits.append((distance, edge))
        if not hits:
            continue
        first = min(distance for distance, _ in hits)
        for distance, edge in hits:
            if edge in ("top", "left") and np.isclose(distance, first, rtol=0, atol=1e-8):
                choices.append((distance, 0 if edge == "top" else 1, ray, edge))
    if not choices:
        raise ValueError("neither_axis_ray_hits_top_or_left")
    _, _, ray, edge = min(choices, key=lambda value: (value[1], value[0]))
    return ray, edge


def modality_geometry(cached, modality, strategy, estimator):
    """Whole-mask PCA with bilaterally selected tip mean, single mask-extreme
    tip, or side-mean mask tip.

    Junctions only orient the axis; they are never matched as anchors.
    Model predictions remain untouched. There is no local axis refinement.
    """
    if strategy not in ("tip_mean", "mask_extreme", "mask_side_mean"):
        raise ValueError(f"unsupported forceps correspondence strategy: {strategy!r}")
    mask = np.asarray(cached.tool_mask, dtype=bool)
    diagnostics = dict(cached.diagnostics)

    def result(tip, ray=None):
        return ModalityResult(cached.segmentation, mask, cached.keypoints, tip, ray, diagnostics)

    if not mask.any():
        return result(TipResult(None, False, "empty_mask"))
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(float)
    center = points.mean(axis=0)
    ray = estimator.estimate(mask)
    direction = ray.direction.copy()
    axis_center = ray.path.mean(axis=0)

    native_mask = diagnostics.get("native_mask", mask) if modality == "oct" else mask
    junction = ForcepsAnchorDefiner("junction").define(cached.keypoints, native_mask)
    if junction.success and modality == "oct":
        point = junction.point * diagnostics["resample_scale_xy"]
        point = np.array([mask.shape[1] - 1 - point[0], point[1]])
        junction = replace(junction, point=point, source_candidate=point)

    # Preserve native model outputs; only transform copies for geometric use.
    tips = [np.asarray(point, dtype=float).copy()
            for point in cached.keypoints.candidate_points("tip")]
    if modality == "oct":
        for point in tips:
            point *= diagnostics["resample_scale_xy"]
            point[0] = mask.shape[1] - 1 - point[0]
    diagnostics["working_tip_predictions"] = tips
    diagnostics["working_junction"] = junction.point if junction.success else None
    direction_resolved = False
    if junction.success and tips:
        mean_tip = np.mean(tips, axis=0)
        diagnostics["mean_predicted_tip"] = mean_tip
        hint = mean_tip - junction.point
        alignment = float(np.dot(direction, hint))
        if abs(alignment) > 1e-8:
            if alignment < 0:
                direction = -direction
            direction_resolved = True
            diagnostics["axis_direction_source"] = "junction_to_tips"
        else:
            diagnostics["direction_fallback_reason"] = "junction_to_tips_orthogonal_or_zero"
    else:
        diagnostics["direction_fallback_reason"] = "missing_junction" if not junction.success else "missing_tips"
    if not direction_resolved:
        try:
            direction, edge = boundary_tip_direction(axis_center, direction, mask.shape)
        except ValueError:
            # Some lines exit only bottom/right. A deterministic upward
            # orientation keeps the mask-extreme fallback defined there too.
            if direction[1] > 0 or (abs(direction[1]) <= 1e-12 and direction[0] > 0):
                direction = -direction
            diagnostics["axis_direction_source"] = "upward_when_no_top_left_exit"
        else:
            diagnostics["axis_direction_source"] = f"{modality}_boundary_{edge}"
            axis = 0 if edge == "left" else 1
            distance = -axis_center[axis] / direction[axis]
            diagnostics["tip_boundary_point"] = axis_center + distance * direction
            diagnostics["tip_boundary_edge"] = edge

    diagnostics["correspondence_strategy"] = strategy
    if strategy == "tip_mean":
        point = np.mean(tips, axis=0)
        anchor = TipResult(point, True, source_channel="tip_mean", source_candidate=point.copy())
    elif strategy == "mask_side_mean":
        point, side_points = bilateral_extreme_tip(points, axis_center, direction)
        diagnostics["mask_side_points"] = side_points
        anchor = TipResult(point, True, source_channel="mask_side_mean", source_candidate=point.copy())
    else:
        point, _ = extreme_tip(points, axis_center, direction)
        anchor = TipResult(point, True, source_channel="mask_extreme", source_candidate=point.copy())
    ray = replace(ray, direction=direction, anchor=anchor.point)
    return result(anchor, ray)


def extreme_tip(points, center, direction):
    """Furthest actual mask pixel, then its orthogonal projection onto the axis."""
    projections = (points - center) @ direction
    candidates = points[np.isclose(projections, projections.max(), rtol=0, atol=1e-8)]
    normal = np.array([-direction[1], direction[0]])
    raw = candidates[np.argmin(np.abs((candidates - center) @ normal))].copy()
    projected = center + np.dot(raw - center, direction) * direction
    return raw, projected


def bilateral_extreme_tip(points, center, direction):
    """Two independent tip-most points -- one from each side of the axis
    line through ``center`` -- averaged into one anchor.

    Fixes ``extreme_tip``'s failure mode: the single farthest-along-axis
    pixel often leans toward one side of an asymmetric or rounded tool tip
    instead of sitting on its centerline. Splitting the mask by which side
    of the axis each pixel falls on, taking each side's own farthest point,
    then averaging the two pulls the anchor back toward the centerline
    regardless of that asymmetry. Falls back to the single extreme point
    when the whole mask lies on one side (e.g. a 1px-wide sliver).
    """
    normal = np.array([-direction[1], direction[0]])
    lateral = (points - center) @ normal
    axial = (points - center) @ direction
    sides = []
    for side_mask in (lateral <= 0, lateral > 0):
        if not side_mask.any():
            continue
        side_points, side_axial = points[side_mask], axial[side_mask]
        sides.append(side_points[np.argmax(side_axial)].copy())
    anchor = np.mean(sides, axis=0) if len(sides) == 2 else sides[0].copy()
    return anchor, tuple(sides)
