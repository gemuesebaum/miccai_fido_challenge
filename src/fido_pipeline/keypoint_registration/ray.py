"""Local, tip-anchored ray direction estimate.

Deliberately NOT the whole-skeleton median/PCA axis notebook 34 used for
GT tips -- a local estimate right at the tip is meant to capture the
tool's LOCAL orientation, which matters more than the whole tool's average
axis when the tool is even slightly curved.

``MaskRadiusRayEstimator`` takes every raw-mask pixel within a fixed pixel
radius of the tip and PCA-fits a direction through them -- no
skeletonization at all. Skeleton-based estimators (a fixed-step graph walk,
and a fixed-radius query over the skeleton) were tried and dropped: both
depend on ``skimage.morphology.skeletonize``, which can manufacture
spurious forks/branches purely from mask-boundary noise that aren't real
tool topology, exactly the failure mode this estimator exists to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseclass import RayEstimator
from .results import RayResult


def _nearest_foreground_point(foreground_mask: np.ndarray, point_xy: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(foreground_mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    distances = np.linalg.norm(points - np.asarray(point_xy), axis=1)
    return points[np.argmin(distances)]


def _direction_from_points(points: np.ndarray, tip: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """PCA-fit direction through ``points`` (a walked path or a radius
    neighborhood -- either way, just a point cloud), oriented to point from
    those points toward the tip."""
    if len(points) >= 2:
        centered = points - points.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        origin = points.mean(axis=0)
    else:
        direction = np.asarray(tip, dtype=np.float64) - anchor
        origin = anchor
    to_tip = np.asarray(tip, dtype=np.float64) - origin
    if np.dot(direction, to_tip) < 0:
        direction = -direction
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 0 else np.array([1.0, 0.0])


@dataclass(slots=True)
class MaskRadiusRayEstimator(RayEstimator):
    """PCA-fit direction over every raw tool-MASK pixel within ``radius_px``
    of the tip -- no skeletonization at all.

    Motivation: skeletonization can manufacture spurious forks/branches
    purely from mask-boundary noise that aren't real tool topology.
    Reading the raw mask sidesteps that failure mode entirely, at the cost
    of a width-related bias a skeleton-based fit wouldn't have: raw mask
    pixels carry the tool's WIDTH into the fit (a wider/proximal section
    contributes more pixels than the tapering tip does), whereas a
    skeleton would already be reduced to a single-pixel-wide centerline.
    Minor for a fairly uniform-width tool; worth watching for one that
    tapers a lot. ``anchor`` here is just the mask pixel nearest the tip;
    ``RayResult.skeleton`` is an all-False placeholder since no skeleton
    was computed -- ``visualization.py`` just won't highlight one.
    """

    radius_px: float = 128.0

    def estimate(self, mask: np.ndarray, tip: np.ndarray) -> RayResult:
        anchor = _nearest_foreground_point(mask, tip)
        ys, xs = np.nonzero(mask)
        points = np.column_stack((xs, ys)).astype(np.float64)
        distances = np.linalg.norm(points - anchor, axis=1)
        neighborhood = points[distances <= self.radius_px]
        direction = _direction_from_points(neighborhood, tip, anchor)
        no_skeleton = np.zeros_like(mask, dtype=bool)
        return RayResult(skeleton=no_skeleton, anchor=anchor, path=neighborhood, direction=direction)


@dataclass(slots=True)
class MaskPCAAxisEstimator(RayEstimator):
    """Robust whole-mask principal axis, oriented toward the forceps anchor.

    The mask is optionally eroded before PCA so jagged boundaries and thin
    side reflections contribute less. If erosion destroys the mask, the
    original foreground is used. Connectivity is intentionally irrelevant:
    separated jaw tips and small shaft gaps still describe one tool axis.
    """

    erosion_radius_px: int = 1

    def estimate(self, mask: np.ndarray, tip: np.ndarray | None = None) -> RayResult:
        from skimage.morphology import disk, erosion

        foreground = np.asarray(mask, dtype=bool)
        if not foreground.any():
            raise ValueError("cannot estimate a forceps axis from an empty mask")
        working = foreground
        if self.erosion_radius_px > 0:
            eroded = erosion(foreground, disk(self.erosion_radius_px))
            if np.count_nonzero(eroded) >= 2:
                working = eroded
        ys, xs = np.nonzero(working)
        points = np.column_stack((xs, ys)).astype(np.float64)
        # PCA needs no correspondence. An optional tip only resolves its sign.
        center = points.mean(axis=0)
        anchor = center if tip is None else _nearest_foreground_point(foreground, tip)
        direction = _direction_from_points(points, center if tip is None else np.asarray(tip), anchor)
        return RayResult(
            skeleton=np.zeros_like(foreground), anchor=anchor,
            path=points, direction=direction,
        )
