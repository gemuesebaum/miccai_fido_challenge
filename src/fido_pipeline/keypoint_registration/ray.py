"""Local, tip-anchored skeleton-ray direction estimate.

Deliberately NOT the whole-skeleton median/PCA axis notebook 34 used for
GT tips -- a local estimate right at the tip is meant to capture the
tool's LOCAL orientation, which matters more than the whole tool's average
axis when the tool is even slightly curved.

Three ways to pick "which nearby pixels count": ``SkeletonWalkRayEstimator``
walks a fixed number of skeleton-graph steps (connectivity-based -- stalls
if the skeleton has a small gap/disruption right near the tip);
``SkeletonRadiusRayEstimator`` instead takes every skeleton pixel within a
fixed pixel radius of the anchor (a pure spatial query, ignoring
connectivity entirely -- robust to that same disruption, at the cost of
averaging across a genuine bend, or across a fork, if the radius is too
large); ``MaskRadiusRayEstimator`` does the same radius query on the raw
mask instead of a skeleton at all, sidestepping skeleton-manufactured
forks entirely at the cost of a width-related bias skeletons don't have.
None wins outright; which one to use is a real thing to compare on a
cannula subset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.morphology import skeletonize

from .baseclass import RayEstimator
from .results import RayResult


def _nearest_foreground_point(foreground_mask: np.ndarray, point_xy: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(foreground_mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    distances = np.linalg.norm(points - np.asarray(point_xy), axis=1)
    return points[np.argmin(distances)]


# Kept as a separate name at the call sites below (both currently just alias
# this one function) since "skeleton" vs "mask" foreground are conceptually
# different inputs, even though the nearest-point computation is identical.
_nearest_skeleton_point = _nearest_foreground_point


def _walk_skeleton(skeleton_mask: np.ndarray, start_xy: np.ndarray, max_steps: int) -> np.ndarray:
    height, width = skeleton_mask.shape
    start = (int(round(start_xy[0])), int(round(start_xy[1])))
    visited = {start}
    path = [start]
    current = start
    for _ in range(max_steps):
        x, y = current
        neighbors = [
            (x + dx, y + dy)
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (dx, dy) != (0, 0)
            and 0 <= y + dy < height and 0 <= x + dx < width
            and skeleton_mask[y + dy, x + dx]
            and (x + dx, y + dy) not in visited
        ]
        if not neighbors:
            break
        if len(neighbors) == 1 or len(path) < 2:
            next_point = neighbors[0]
        else:
            previous_direction = np.array(path[-1]) - np.array(path[-2])

            def alignment(candidate):
                direction = np.array(candidate) - np.array(current)
                return -np.dot(direction, previous_direction)

            next_point = min(neighbors, key=alignment)
        visited.add(next_point)
        path.append(next_point)
        current = next_point
    return np.array(path, dtype=np.float64)


def _direction_from_points(points: np.ndarray, tip: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """PCA-fit direction through ``points`` (a walked path or a radius
    neighborhood -- either way, just a point cloud), oriented to point from
    those points toward the tip."""
    if len(points) >= 2:
        centered = points - points.mean(axis=0)
        _, _, vt = np.linalg.svd(centered)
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
class SkeletonWalkRayEstimator(RayEstimator):
    """Connectivity-based: walks a fixed number of skeleton-graph steps
    from the tip's nearest skeleton pixel."""

    max_steps: int = 15  # 10-20px local walk from the tip along the skeleton

    def estimate(self, mask: np.ndarray, tip: np.ndarray) -> RayResult:
        skeleton = skeletonize(mask)
        anchor = _nearest_skeleton_point(skeleton, tip)
        path = _walk_skeleton(skeleton, anchor, self.max_steps)
        direction = _direction_from_points(path, tip, anchor)
        return RayResult(skeleton=skeleton, anchor=anchor, path=path, direction=direction)


@dataclass(slots=True)
class SkeletonRadiusRayEstimator(RayEstimator):
    """Spatial-radius-based: takes every skeleton pixel within ``radius_px``
    of the tip's nearest skeleton pixel, connectivity be damned -- robust
    to a small skeleton gap/disruption right near the tip, at the cost of
    averaging across a genuine bend if the radius is too large. 32px is a
    starting guess, not a tuned value -- treat it as an HPO target
    alongside the Tversky alpha/beta and the anchor-slide bound.
    """

    radius_px: float = 32.0

    def estimate(self, mask: np.ndarray, tip: np.ndarray) -> RayResult:
        skeleton = skeletonize(mask)
        anchor = _nearest_skeleton_point(skeleton, tip)
        ys, xs = np.nonzero(skeleton)
        points = np.column_stack((xs, ys)).astype(np.float64)
        distances = np.linalg.norm(points - anchor, axis=1)
        neighborhood = points[distances <= self.radius_px]
        direction = _direction_from_points(neighborhood, tip, anchor)
        return RayResult(skeleton=skeleton, anchor=anchor, path=neighborhood, direction=direction)


@dataclass(slots=True)
class MaskRadiusRayEstimator(RayEstimator):
    """Same radius-neighborhood + PCA idea as ``SkeletonRadiusRayEstimator``,
    but reads points directly off the raw tool MASK instead of its
    skeleton -- never calls ``skeletonize()`` at all.

    Motivation beyond convenience: skeletonization can manufacture spurious
    forks/branches purely from mask-boundary noise that aren't real tool
    topology -- exactly the "OCT skeleton sometimes forks" problem this
    whole family of estimators exists to work around. Reading the raw mask
    sidesteps that failure mode entirely, at the cost of a different bias
    the skeleton-based versions don't have: raw mask pixels carry the
    tool's WIDTH into the fit (a wider/proximal section contributes more
    pixels than the tapering tip does), whereas a skeleton is already
    reduced to a single-pixel-wide centerline. Minor for a fairly uniform-
    width tool; worth watching for one that tapers a lot. ``anchor`` here
    is just the mask pixel nearest the tip (no skeleton-snapping to speak
    of); ``RayResult.skeleton`` is an all-False placeholder since no
    skeleton was computed -- ``visualization.py`` just won't highlight one.
    """

    radius_px: float = 32.0

    def estimate(self, mask: np.ndarray, tip: np.ndarray) -> RayResult:
        anchor = _nearest_foreground_point(mask, tip)
        ys, xs = np.nonzero(mask)
        points = np.column_stack((xs, ys)).astype(np.float64)
        distances = np.linalg.norm(points - anchor, axis=1)
        neighborhood = points[distances <= self.radius_px]
        direction = _direction_from_points(neighborhood, tip, anchor)
        no_skeleton = np.zeros_like(mask, dtype=bool)
        return RayResult(skeleton=no_skeleton, anchor=anchor, path=neighborhood, direction=direction)
