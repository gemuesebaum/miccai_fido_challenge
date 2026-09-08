"""Segmentation-only cannula registration: full-mask PCA axis + a
top-or-left boundary heuristic to find the tip, then a radius-bounded PCA
refit (grown from the tip, capped at the image boundary) to correct the
main-tool direction used for rotation alignment. No tip-detection model at
all -- only the shared production segmentation ensemble.

Promoted from notebook 44's own exploration (validated there, case by
case) into a proper, reusable, class-based pipeline for full-population
benchmarking. Deliberately its OWN small pipeline class rather than a
drop-in ``TipDefiner``/``RayEstimator`` pair for
``ToolKeypointRegistrationPipeline``: that pipeline's OCT branch defines
the tip on the NATIVE (pre-flip) mask and only remaps the resulting POINT
into working space afterward -- correct for a real keypoint model trained
on native orientation, but wrong here, since the boundary heuristic reads
which edge of the frame the tool visibly enters, and the horizontal flip
between native and working space changes that. Notebook 44 computed the
whole heuristic directly on the already-flipped WORKING mask for both
modalities; this module reproduces exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from fido_pipeline.data.models import FidoCase
from fido_pipeline.evaluation import FidoHomographyEvaluator

from .baseclass import ToolSegmenter
from .pipeline import compose_source_homography
from .registration import TipAxisTverskyRegistrar
from .results import KeypointResult, ModalityResult, PipelineResult, RayResult, TipResult
from .segmentation import build_ensemble_segmenters

TOOL_NAME = "cannula"
OCT_NATIVE_SHAPE = (128, 512)      # (height, width) -- the production OCT ensemble's own output shape
OCT_RESAMPLE_SHAPE = (512, 512)    # (height, width) -- working-space canvas both modalities are compared in
ROTATION_RANGE_DEG = 5.0           # axis-derived rotation may wiggle +/- this many degrees
PRECISION_RECALL_BETA = 0.25       # precision weight is always (1 - PRECISION_RECALL_BETA)
SCALE_SEARCH_BOUNDS = (0.1, 3.0)   # narrowed from TipAxisTverskyRegistrar's own (0.1, 30.0) default -- see its docstring


def mask_pca_axis(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid + principal direction (SVD of the centered foreground point
    cloud) over every foreground pixel. A line has two opposite directions
    -- PCA alone can't tell which end is the tip; sign is resolved by
    ``pick_tip_direction``."""
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    return centroid, direction / np.linalg.norm(direction)


def _exit_boundary(point: np.ndarray, direction: np.ndarray, shape: tuple[int, int]) -> tuple[str, float]:
    """Which image edge (top/bottom/left/right) a ray from ``point`` along
    ``direction`` exits through first, and how far."""
    height, width = shape
    dx, dy = direction
    candidates = []
    if dx > 0:
        candidates.append(((width - 1 - point[0]) / dx, "right"))
    if dx < 0:
        candidates.append(((0 - point[0]) / dx, "left"))
    if dy > 0:
        candidates.append(((height - 1 - point[1]) / dy, "bottom"))
    if dy < 0:
        candidates.append(((0 - point[1]) / dy, "top"))
    candidates = [(t, boundary) for t, boundary in candidates if t > 0]
    if not candidates:
        raise ValueError("direction does not exit the frame from this point")
    t, boundary = min(candidates)
    return boundary, t


def pick_tip_direction(centroid: np.ndarray, axis_direction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Of the axis's two opposite directions, the one that exits through
    the **top or left** edge is the tip direction -- instruments are drawn
    entering the frame from one side, so exactly one of the two directions
    always qualifies (the other necessarily exits the opposite pair of
    edges), except for a measure-zero corner case."""
    chosen = None
    for direction in (axis_direction, -axis_direction):
        boundary, _ = _exit_boundary(centroid, direction, shape)
        if boundary in ("top", "left"):
            chosen = direction
    if chosen is None:
        raise ValueError("axis exits neither top nor left -- ambiguous tip direction")
    return chosen


def extreme_point_along(mask: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """The foreground pixel with the largest projection onto ``direction``
    -- a geometric extreme, not a model prediction."""
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    projections = points @ direction
    return points[np.argmax(projections)]


def radius_bounded_direction(mask: np.ndarray, tip_point: np.ndarray, initial_direction: np.ndarray) -> np.ndarray:
    """Refine ``initial_direction`` using only the mask within a
    tip-anchored radius.

    Grows a disk centered on ``tip_point`` just far enough to cover every
    foreground pixel of ``mask`` -- but stops early if that radius would
    push past an image boundary, since the tip sits near one edge of the
    frame and an unbounded disk would extrapolate past pixels that were
    never segmented. PCA is then re-run on only the disk-covered pixels;
    the result's sign is resolved to agree with ``initial_direction`` (PCA
    alone is sign-ambiguous, but the boundary heuristic already picked a
    side). This is a local correction against a curved tool, or a stray
    blob elsewhere in the mask, pulling the full-mask PCA axis away from
    the true tip-local tool direction -- the direction that actually
    matters for rotation/degree alignment.
    """
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    distance_from_tip = np.linalg.norm(points - tip_point, axis=1)

    radius_to_cover_mask = distance_from_tip.max()
    radius_to_boundary = min(tip_point[0], width - 1 - tip_point[0], tip_point[1], height - 1 - tip_point[1])
    radius = min(radius_to_cover_mask, radius_to_boundary)

    covered_points = points[distance_from_tip <= radius]
    centroid = covered_points.mean(axis=0)
    _, _, vt = np.linalg.svd(covered_points - centroid, full_matrices=False)
    direction = vt[0] / np.linalg.norm(vt[0])
    if np.dot(direction, initial_direction) < 0:
        direction = -direction
    return direction


def _placeholder_keypoints(mask_shape: tuple[int, int]) -> KeypointResult:
    """No keypoint model runs here at all -- an empty placeholder, never
    read by anything downstream (``TipAxisTverskyRegistrar`` only consumes
    ``tool_mask``/``tip``/``ray``)."""
    return KeypointResult(
        heatmap=np.zeros((1, *mask_shape), dtype=np.float32), presence=np.zeros(1),
        channel_names=("tip",), candidates={},
    )


def tip_and_direction(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full geometry chain for one modality's working-space mask: full-mask
    PCA axis -> boundary-heuristic tip direction -> extreme-point tip ->
    radius-bounded corrected direction. Raises ``ValueError`` on an empty
    mask or an ambiguous tip direction -- callers treat that as a
    per-case, per-modality failure, not a crash."""
    if not mask.any():
        raise ValueError("empty tool mask")
    centroid, pca_direction = mask_pca_axis(mask)
    tip_direction = pick_tip_direction(centroid, pca_direction, mask.shape)
    tip_point = extreme_point_along(mask, tip_direction)
    corrected_direction = radius_bounded_direction(mask, tip_point, tip_direction)
    return tip_point, corrected_direction


def _build_modality_result(
    *, prediction, mask_working: np.ndarray, tip_point: np.ndarray, direction: np.ndarray,
    native_mask: np.ndarray | None = None, diagnostics: dict | None = None,
) -> ModalityResult:
    diagnostics = dict(diagnostics or {})
    if native_mask is not None:
        diagnostics["native_mask"] = native_mask
    tip = TipResult(point=tip_point, success=True, source_channel=None, source_candidate=tip_point)
    ray = RayResult(
        skeleton=np.zeros_like(mask_working, dtype=bool),  # no skeleton computed -- PCA reads the raw mask directly
        anchor=tip_point, path=np.column_stack(np.nonzero(mask_working)[::-1]).astype(np.float64), direction=direction,
    )
    return ModalityResult(
        segmentation=prediction, tool_mask=mask_working, keypoints=_placeholder_keypoints(mask_working.shape),
        tip=tip, ray=ray, diagnostics=diagnostics,
    )


@dataclass(slots=True)
class PCABoundaryCannulaPipeline:
    """Segmentation + PCA-boundary geometry cannula registration -- no
    keypoint model anywhere. Mirrors ``ToolKeypointRegistrationPipeline``'s
    overall shape (segment both modalities, derive a tip+axis per
    modality, register with ``TipAxisTverskyRegistrar``) but is fully
    self-contained since every step past segmentation is deterministic
    mask geometry rather than model inference -- see module docstring for
    why this is its own class rather than reusing that pipeline directly.
    """

    tool_name: str
    cf_segmenter: ToolSegmenter
    oct_segmenter: ToolSegmenter
    registrar: TipAxisTverskyRegistrar
    oct_resample_shape: tuple[int, int] = OCT_RESAMPLE_SHAPE
    fallback_homography: np.ndarray = field(default_factory=lambda: np.eye(3))
    evaluator: FidoHomographyEvaluator | None = None

    def run(self, case: FidoCase) -> PipelineResult:
        try:
            cf_result = self._run_cf(case)
            oct_result = self._run_oct(case)
        except ValueError as error:
            return PipelineResult(
                case_id=case.case_id, tool_name=self.tool_name, success=False, failure_reason=str(error),
                cf=None, oct=None, fit=None, homography=self.fallback_homography.copy(),
                ground_truth_evaluation=None,
            )

        fit = self.registrar.fit(cf_result, oct_result)
        homography = compose_source_homography(cf_result, oct_result, fit.homography)
        evaluation = None
        if self.evaluator is not None and case.ground_truth is not None:
            evaluation = self.evaluator.evaluate(homography, reference_homography=case.ground_truth)
        return PipelineResult(
            case_id=case.case_id, tool_name=self.tool_name, success=True, failure_reason=None,
            cf=cf_result, oct=oct_result, fit=fit, homography=homography,
            ground_truth_evaluation=evaluation,
        )

    def _run_cf(self, case: FidoCase) -> ModalityResult:
        prediction = self.cf_segmenter.segment(case.microscope_image)
        mask_working = self.cf_segmenter.tool_mask(prediction, self.tool_name)  # native == working space for CF
        tip_point, direction = tip_and_direction(mask_working)
        return _build_modality_result(
            prediction=prediction, mask_working=mask_working, tip_point=tip_point, direction=direction,
        )

    def _run_oct(self, case: FidoCase) -> ModalityResult:
        prediction = self.oct_segmenter.segment(case.oct_volume)
        # `mask_native` is a true-orientation view, kept only as a diagnostic
        # (unlike the real pipeline, no keypoint model consumes it here).
        # `mask_working` is built directly from the raw deployed-orientation
        # mask via a single resize, matching notebook 44 exactly.
        mask_native = self.oct_segmenter.tool_mask(prediction, self.tool_name)
        mask_deployed = self.oct_segmenter.tool_mask(prediction, self.tool_name, native_orientation=False)
        native_height, native_width = mask_deployed.shape
        resample_height, resample_width = self.oct_resample_shape
        mask_working = cv2.resize(
            mask_deployed.astype(np.uint8), (resample_width, resample_height), interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        resample_scale_xy = np.array([resample_width / native_width, resample_height / native_height])

        tip_point, direction = tip_and_direction(mask_working)
        return _build_modality_result(
            prediction=prediction, mask_working=mask_working, tip_point=tip_point, direction=direction,
            native_mask=mask_native, diagnostics={"resample_scale_xy": resample_scale_xy},
        )


def build_pipeline(
    *, train_root: Path, roma_repository: Path | str = Path("external/romav2"),
    provider_device: str = "auto", evaluate_against_ground_truth: bool = True,
) -> PCABoundaryCannulaPipeline:
    """Assemble the notebook-44-validated PCA-boundary cannula pipeline:
    the production ensemble segmenters, full-mask PCA + top-or-left
    boundary heuristic for the tip, radius-bounded PCA refinement for the
    axis, and the same ``TipAxisTverskyRegistrar`` settings (beta=0.25,
    +/-5deg rotation wiggle, (0.1, 3.0) scale bounds) the real cannula
    standard (``cannula.build_pipeline``) uses. No tip-detection model
    anywhere -- segmentation is the only model inference this pipeline runs.
    """
    train_root = Path(train_root)
    cf_segmenter, oct_segmenter = build_ensemble_segmenters(
        train_root=train_root, cf_output_shape=(1024, 1024), oct_output_shape=OCT_NATIVE_SHAPE,
        roma_repository=roma_repository, device=provider_device,
    )
    registrar = TipAxisTverskyRegistrar(
        tversky_alpha=1.0 - PRECISION_RECALL_BETA, tversky_beta=PRECISION_RECALL_BETA,
        anchor_slide_bound_px=0.0, rotation_range_deg=ROTATION_RANGE_DEG, scale_search_bounds=SCALE_SEARCH_BOUNDS,
    )
    return PCABoundaryCannulaPipeline(
        tool_name=TOOL_NAME, cf_segmenter=cf_segmenter, oct_segmenter=oct_segmenter, registrar=registrar,
        evaluator=(
            FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20))
            if evaluate_against_ground_truth else None
        ),
    )
