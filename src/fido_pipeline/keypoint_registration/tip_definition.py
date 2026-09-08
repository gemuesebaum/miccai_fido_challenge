"""Turning a keypoint extractor's raw tip candidate(s) into one definite tip point.

Kept as its own pluggable step (not baked into ``KeypointExtractor``)
because this is exactly the kind of thing worth varying and comparing
across a cannula test subset -- see ``RayExtremeTipDefiner`` for a
genuinely different definition of "the tip" built from the same raw
candidates, and ``HighestConfidenceTipDefiner`` for a different policy on
resolving multiple candidates rather than failing on them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseclass import TipDefiner
from .results import KeypointResult, TipResult


@dataclass(slots=True)
class PassthroughTipDefiner(TipDefiner):
    """The tip IS the model's own predicted point -- passes it through
    unchanged. Fails (no silent guessing) when the channel has zero or more
    than one candidate; a real multi-candidate policy (e.g. highest
    heatmap response) can replace this later without touching anything
    else in the pipeline."""

    channel: str = "tip"

    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        candidates = keypoints.candidate_points(self.channel)
        if len(candidates) == 0:
            return TipResult(point=None, success=False, reason="no_candidates", source_channel=self.channel)
        if len(candidates) > 1:
            return TipResult(point=None, success=False, reason="multiple_candidates", source_channel=self.channel)
        return TipResult(
            point=candidates[0], success=True, source_channel=self.channel, source_candidate=candidates[0],
        )


@dataclass(slots=True)
class RayExtremeTipDefiner(TipDefiner):
    """Redefines the tip as the mask's own most extreme foreground pixel,
    not whatever exact pixel the heatmap peaked at.

    Still needs exactly one raw candidate (same failure policy as
    ``PassthroughTipDefiner``) to know *which end* of the tool is the tip --
    from there: direction = candidate - mask centroid (center of mass),
    then project every foreground mask pixel onto that direction and take
    the one with the largest projection. The result is guaranteed to
    actually lie on the segmented mask, unlike the raw heatmap peak, at the
    cost of depending entirely on the mask's own quality/extent.

    ``smoothing_radius_px`` (default 1.5, ``0`` reproduces the exact hard-
    argmax point above with no further change) then averages every mask
    pixel within that radius of the extreme point into the final tip --
    the single furthest pixel is a hard argmax over a blocky, quantized
    boundary (especially at low OCT resolution), so which exact pixel wins
    can be somewhat arbitrary; a small local average smooths that out.
    Note this systematically pulls the estimate slightly INWARD (into the
    mask): the disc's "outside the mask" half has no pixels to contribute,
    so the mean is pulled toward the populated side -- small and likely
    beneficial at 1-2px (the raw edge pixel is the least reliable part of
    a thresholded mask anyway), but worth knowing about if the tip
    consistently lands a bit short of where you'd expect.
    """

    channel: str = "tip"
    smoothing_radius_px: float = 1.5

    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        candidates = keypoints.candidate_points(self.channel)
        if len(candidates) == 0:
            return TipResult(point=None, success=False, reason="no_candidates", source_channel=self.channel)
        if len(candidates) > 1:
            return TipResult(point=None, success=False, reason="multiple_candidates", source_channel=self.channel)
        candidate = candidates[0]
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return TipResult(
                point=None, success=False, reason="empty_mask",
                source_channel=self.channel, source_candidate=candidate,
            )
        points = np.column_stack((xs, ys)).astype(np.float64)
        centroid = points.mean(axis=0)
        direction = candidate - centroid
        norm = np.linalg.norm(direction)
        if norm == 0:
            return TipResult(
                point=None, success=False, reason="candidate_at_centroid",
                source_channel=self.channel, source_candidate=candidate,
            )
        direction = direction / norm
        projections = (points - centroid) @ direction
        extreme_point = points[np.argmax(projections)]

        final_point = extreme_point
        if self.smoothing_radius_px > 0:
            distances = np.linalg.norm(points - extreme_point, axis=1)
            neighborhood = points[distances <= self.smoothing_radius_px]
            final_point = neighborhood.mean(axis=0)

        return TipResult(point=final_point, success=True, source_channel=self.channel, source_candidate=candidate)


@dataclass(slots=True)
class HighestConfidenceTipDefiner(TipDefiner):
    """The tip IS the model's own predicted point, like ``PassthroughTipDefiner``
    -- but when the channel has multiple candidates, resolves the ambiguity
    instead of failing on it: picks whichever candidate has the highest raw
    heatmap response (the same value ``peak_local_max`` itself used to find
    it in the first place -- no extra computation, just a different
    tie-break). Motivated by tools known to have exactly one physical tip
    (cannula): a second local maximum is either spurious noise or a
    genuinely less confident prediction, so argmax over the raw probability
    is a well-founded policy, not a guess.

    Still fails on zero candidates -- that failure mode is unrelated to
    this policy and shared with every other ``TipDefiner``. Every rejected
    candidate is recorded on ``TipResult.excluded_candidates`` so a plot can
    show exactly which prediction was chosen and which was passed over.
    """

    channel: str = "tip"

    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        candidates = keypoints.candidate_points(self.channel)
        if len(candidates) == 0:
            return TipResult(point=None, success=False, reason="no_candidates", source_channel=self.channel)
        channel_index = keypoints.channel_names.index(self.channel)
        heatmap = keypoints.heatmap[channel_index]
        # candidate coordinates are (x, y) floats built from peak_local_max's own
        # integer pixel indices (see keypoints.py's _extract_candidates), so
        # round-tripping through round() here recovers the exact original pixel.
        confidences = [float(heatmap[int(round(y)), int(round(x))]) for x, y in candidates]
        best_index = int(np.argmax(confidences))
        chosen = candidates[best_index]
        excluded = [candidate for index, candidate in enumerate(candidates) if index != best_index]
        return TipResult(
            point=chosen, success=True, source_channel=self.channel, source_candidate=chosen,
            excluded_candidates=excluded,
        )


@dataclass(slots=True)
class CorrectedTipDefiner(TipDefiner):
    """``HighestConfidenceTipDefiner``'s multi-candidate resolution, optionally
    followed by ``RayExtremeTipDefiner``'s mask-extreme-point redefinition --
    the two concerns this pipeline actually needs together (a cannula has
    one physical tip, AND the raw heatmap peak may not sit exactly on the
    mask boundary), exposed as one categorical HPO knob instead of two
    separately-composed objects.

    ``smoothing_radius_px=0`` (default) skips the mask-extreme redefinition
    entirely -- the result is then identical to ``HighestConfidenceTipDefiner``,
    i.e. "no tip correction". Any positive radius redefines the
    confidence-chosen candidate as the mask's own most extreme pixel along
    the candidate-minus-centroid direction, then locally averages every
    mask pixel within that radius of the extreme point (see
    ``RayExtremeTipDefiner``'s docstring for why -- denoising a blocky,
    quantized low-res boundary). ``excluded_candidates`` is still recorded
    from the confidence step either way.
    """

    channel: str = "tip"
    smoothing_radius_px: float = 0.0

    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        candidates = keypoints.candidate_points(self.channel)
        if len(candidates) == 0:
            return TipResult(point=None, success=False, reason="no_candidates", source_channel=self.channel)
        channel_index = keypoints.channel_names.index(self.channel)
        heatmap = keypoints.heatmap[channel_index]
        confidences = [float(heatmap[int(round(y)), int(round(x))]) for x, y in candidates]
        best_index = int(np.argmax(confidences))
        chosen = candidates[best_index]
        excluded = [candidate for index, candidate in enumerate(candidates) if index != best_index]

        if self.smoothing_radius_px <= 0:
            return TipResult(
                point=chosen, success=True, source_channel=self.channel, source_candidate=chosen,
                excluded_candidates=excluded,
            )

        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return TipResult(
                point=None, success=False, reason="empty_mask",
                source_channel=self.channel, source_candidate=chosen, excluded_candidates=excluded,
            )
        points = np.column_stack((xs, ys)).astype(np.float64)
        centroid = points.mean(axis=0)
        direction = chosen - centroid
        norm = np.linalg.norm(direction)
        if norm == 0:
            return TipResult(
                point=None, success=False, reason="candidate_at_centroid",
                source_channel=self.channel, source_candidate=chosen, excluded_candidates=excluded,
            )
        direction = direction / norm
        projections = (points - centroid) @ direction
        extreme_point = points[np.argmax(projections)]
        distances = np.linalg.norm(points - extreme_point, axis=1)
        neighborhood = points[distances <= self.smoothing_radius_px]
        final_point = neighborhood.mean(axis=0)

        return TipResult(
            point=final_point, success=True, source_channel=self.channel, source_candidate=chosen,
            excluded_candidates=excluded,
        )


@dataclass(slots=True)
class ForcepsAnchorDefiner(TipDefiner):
    """Select a predicted junction (or an explicit tip-mean diagnostic).

    Bilateral junction versus mask-extreme selection lives in forceps.geometry.
    There is no centre-of-mass registration anchor or automatic local fallback.
    """

    strategy: str = "junction"  # junction | tip_mean

    def define(self, keypoints: KeypointResult, mask: np.ndarray) -> TipResult:
        if self.strategy == "junction":
            candidates = keypoints.candidate_points("junction")
            if not candidates:
                return TipResult(None, False, "no_junction", source_channel="junction")
            channel_index = keypoints.channel_names.index("junction")
            heatmap = keypoints.heatmap[channel_index]
            confidences = [float(heatmap[int(round(y)), int(round(x))]) for x, y in candidates]
            best = int(np.argmax(confidences))
            return TipResult(
                candidates[best], True, source_channel="junction",
                source_candidate=candidates[best],
                excluded_candidates=[point for index, point in enumerate(candidates) if index != best],
            )
        if self.strategy == "tip_mean":
            candidates = list(keypoints.candidate_points("tip"))
            if len(candidates) < 2:
                return TipResult(
                    None, False, f"need_two_tips_got_{len(candidates)}", source_channel="tip",
                    excluded_candidates=list(candidates),
                )
            if len(candidates) > 2:
                channel_index = keypoints.channel_names.index("tip")
                heatmap = keypoints.heatmap[channel_index]
                candidates = sorted(
                    candidates,
                    key=lambda point: float(heatmap[int(round(point[1])), int(round(point[0]))]),
                    reverse=True,
                )[:2]
            anchor = np.mean(np.stack(candidates), axis=0)
            return TipResult(
                anchor, True, source_channel="tip", source_candidate=anchor,
                excluded_candidates=list(candidates),
            )
        raise ValueError(
            "strategy must be 'junction' or 'tip_mean'"
        )
