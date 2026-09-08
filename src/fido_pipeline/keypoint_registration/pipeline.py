"""Top-level tool-keypoint registration pipeline.

CF and OCT each run their own segmentation -> keypoint extraction -> tip
definition -> ray estimation chain (mirrored, but not identical -- OCT's
keypoint step needs a mask, CF's needs the raw image), then a
``Registrar`` brings both together into one homography.

Split into a ``precompute()``/``finish()`` pair (with ``run()`` just being
``finish(precompute(case))``) specifically so an HPO sweep can precompute
segmentation+keypoints ONCE per case -- the only genuinely expensive
(model-inference) steps -- and cheaply re-run ``finish()`` with a different
``TipDefiner``/``RayEstimator``/``Registrar`` per trial against the same
cached ``PrecomputedCase``, without ever re-running a model.

A failed tip definition (ambiguous/absent candidates, most likely) is a
recorded OUTCOME, not an exception -- ``ModalityResult.tip.success=False``
and ``.ray=None``, with the segmentation/keypoint results that DID succeed
still returned intact, so a failure is something you can actually look at
(which candidate(s) fired, on which mask) rather than something that just
discards everything. ``finish()`` only ever raises internally for a
genuinely unexpected error (a model failing to load, a malformed case),
caught by ``run()`` and reported as ``PipelineResult.success=False`` with
``failure_reason`` set and ``homography`` falling back to
``fallback_homography`` -- the same try/except convention
``FidoRegistrationPipeline.predict`` already uses elsewhere in this
project, so a batch run over many cases never stops on one bad case.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from fido_pipeline.data.models import FidoCase
from fido_pipeline.evaluation import FidoHomographyEvaluator

from .baseclass import KeypointExtractor, RayEstimator, Registrar, TipDefiner, ToolSegmenter
from .results import ModalityResult, PipelineResult


class PipelineFailure(Exception):
    """Raised by one branch of ``ToolKeypointRegistrationPipeline.run``, caught by ``run`` itself."""


def compose_source_homography(
    cf_result: ModalityResult, oct_result: ModalityResult, working_space_homography: np.ndarray,
) -> np.ndarray:
    """``FidoRegistrationPipeline.register_masks``'s own formula
    (``deployment/pipeline.py``): ``inv(fundus.source_to_mask) @ mask_h
    @ oct.source_to_mask`` -- using the real, already-resolved
    ``source_to_mask`` matrices on each ``MaskPrediction`` rather than
    re-deriving the official normalized-square convention by hand (see
    notebook 40's own investigation of getting this wrong the first
    time). ``mask_h`` bridges a working-space homography (OCT working
    space -> CF working space, e.g. ``RegistrationFit.homography`` or a
    ``GradientTverskyRefiner``-refined version of it) to
    ``oct_result.segmentation.mask``'s own pixel space via a pure resize
    (both already flip-oriented, same orientation). Module-level (not just
    a method) so anything downstream of a ``RegistrationFit`` -- like the
    optional gradient refinement stage -- can reuse it without needing a
    ``ToolKeypointRegistrationPipeline`` instance at all.
    """
    scale_xy = oct_result.diagnostics["resample_scale_xy"]
    resize_deployed_to_working = np.diag([scale_xy[0], scale_xy[1], 1.0])
    mask_h = working_space_homography @ resize_deployed_to_working
    homography = (
        np.linalg.inv(cf_result.segmentation.source_to_mask) @ mask_h @ oct_result.segmentation.source_to_mask
    )
    return homography / homography[2, 2]


@dataclass(slots=True)
class PrecomputedModality:
    """The cacheable, HPO-parameter-independent half of one modality's
    ``ModalityResult`` -- everything ``finish()`` needs EXCEPT the tip/ray,
    which depend on whichever ``TipDefiner``/``RayEstimator`` a given trial
    passes in."""

    segmentation: object   # fido_pipeline.deployment.MaskPrediction
    tool_mask: np.ndarray  # working space (native for CF, resampled+flipped for OCT)
    keypoints: object      # KeypointResult
    diagnostics: dict


@dataclass(slots=True)
class PrecomputedCase:
    """One case's segmentation+keypoint output, computed once via
    ``ToolKeypointRegistrationPipeline.precompute()`` -- reused across as
    many ``finish()`` calls (different tip/ray/registrar configs) as an HPO
    sweep needs, with the actual model inference never repeated."""

    case_id: str
    cf: PrecomputedModality
    oct: PrecomputedModality
    ground_truth: np.ndarray | None


@dataclass(slots=True)
class ToolKeypointRegistrationPipeline:
    tool_name: str
    cf_segmenter: ToolSegmenter
    cf_keypoint_extractor: KeypointExtractor
    cf_tip_definer: TipDefiner
    cf_ray_estimator: RayEstimator
    oct_segmenter: ToolSegmenter
    oct_keypoint_extractor: KeypointExtractor
    oct_tip_definer: TipDefiner
    oct_ray_estimator: RayEstimator
    registrar: Registrar
    oct_resample_shape: tuple[int, int] = (512, 512)
    fallback_homography: np.ndarray = field(default_factory=lambda: np.eye(3))
    evaluator: FidoHomographyEvaluator | None = None

    def run(self, case: FidoCase) -> PipelineResult:
        try:
            precomputed = self.precompute(case)
        except PipelineFailure as error:
            return PipelineResult(
                case_id=case.case_id, tool_name=self.tool_name, success=False, failure_reason=str(error),
                cf=None, oct=None, fit=None, homography=self.fallback_homography.copy(),
                ground_truth_evaluation=None,
            )
        return self.finish(precomputed)

    def precompute(self, case: FidoCase) -> PrecomputedCase:
        """Run segmentation + keypoint extraction ONCE for both modalities
        -- the only expensive (model-inference) steps -- independent of
        any ``TipDefiner``/``RayEstimator``/``Registrar`` choice. Cache
        the returned ``PrecomputedCase`` and call ``finish()`` on it as
        many times as an HPO sweep needs."""
        return PrecomputedCase(
            case_id=case.case_id, cf=self._precompute_cf(case), oct=self._precompute_oct(case),
            ground_truth=case.ground_truth,
        )

    def finish(
        self, precomputed: PrecomputedCase, *,
        cf_tip_definer: TipDefiner | None = None, cf_ray_estimator: RayEstimator | None = None,
        oct_tip_definer: TipDefiner | None = None, oct_ray_estimator: RayEstimator | None = None,
        registrar: Registrar | None = None,
    ) -> PipelineResult:
        """The cheap (no model inference) part of ``run()``, against an
        already-``precompute()``d case. Every keyword defaults to this
        pipeline's own configured object -- pass an override to try a
        different tip/ray/registrar policy without re-segmenting or
        re-extracting keypoints at all."""
        cf_tip_definer = cf_tip_definer or self.cf_tip_definer
        cf_ray_estimator = cf_ray_estimator or self.cf_ray_estimator
        oct_tip_definer = oct_tip_definer or self.oct_tip_definer
        oct_ray_estimator = oct_ray_estimator or self.oct_ray_estimator
        registrar = registrar or self.registrar

        cf_result = self._finish_cf(precomputed.cf, cf_tip_definer, cf_ray_estimator)
        oct_result = self._finish_oct(precomputed.oct, oct_tip_definer, oct_ray_estimator)

        if not (cf_result.tip.success and oct_result.tip.success):
            reasons = []
            if not cf_result.tip.success:
                reasons.append(f"cf tip definition failed: {cf_result.tip.reason}")
            if not oct_result.tip.success:
                reasons.append(f"oct tip definition failed: {oct_result.tip.reason}")
            return PipelineResult(
                case_id=precomputed.case_id, tool_name=self.tool_name, success=False,
                failure_reason="; ".join(reasons),
                cf=cf_result, oct=oct_result, fit=None, homography=self.fallback_homography.copy(),
                ground_truth_evaluation=None,
            )
        fit = registrar.fit(cf_result, oct_result)
        homography = compose_source_homography(cf_result, oct_result, fit.homography)
        evaluation = None
        if self.evaluator is not None and precomputed.ground_truth is not None:
            evaluation = self.evaluator.evaluate(homography, reference_homography=precomputed.ground_truth)
        return PipelineResult(
            case_id=precomputed.case_id, tool_name=self.tool_name, success=True, failure_reason=None,
            cf=cf_result, oct=oct_result, fit=fit, homography=homography,
            ground_truth_evaluation=evaluation,
        )

    def _precompute_cf(self, case: FidoCase) -> PrecomputedModality:
        segmentation = self.cf_segmenter.segment(case.microscope_image)
        tool_mask = self.cf_segmenter.tool_mask(segmentation, self.tool_name)
        # Kept alongside tool_mask purely for optional downstream consumers (e.g.
        # GradientTverskyRefiner's soft-Tversky objective) -- unused by anything
        # in this module itself, so it can't affect existing behavior.
        tool_probability = self.cf_segmenter.tool_probability(segmentation, self.tool_name)
        image = case.microscope_image.astype(np.float32).transpose(2, 0, 1) / 255.0
        keypoints = self.cf_keypoint_extractor.extract(image)
        return PrecomputedModality(
            segmentation=segmentation, tool_mask=tool_mask, keypoints=keypoints,
            diagnostics={"tool_probability": tool_probability},
        )

    def _finish_cf(
        self, precomputed: PrecomputedModality, tip_definer: TipDefiner, ray_estimator: RayEstimator,
    ) -> ModalityResult:
        tip = tip_definer.define(precomputed.keypoints, precomputed.tool_mask)
        ray = ray_estimator.estimate(precomputed.tool_mask, tip.point) if tip.success else None
        return ModalityResult(
            segmentation=precomputed.segmentation, tool_mask=precomputed.tool_mask,
            keypoints=precomputed.keypoints, tip=tip, ray=ray, diagnostics=precomputed.diagnostics,
        )

    def _precompute_oct(self, case: FidoCase) -> PrecomputedModality:
        segmentation = self.oct_segmenter.segment(case.oct_volume)
        tool_mask_native = self.oct_segmenter.tool_mask(segmentation, self.tool_name)
        forceps_mask_native = self.oct_segmenter.tool_mask(segmentation, "forceps")
        cannula_mask_native = self.oct_segmenter.tool_mask(segmentation, "cannula")
        # Same native-orientation convention as tool_mask_native -- kept purely
        # for optional downstream consumers (e.g. GradientTverskyRefiner), unused
        # by anything in this module itself.
        tool_probability_native = self.oct_segmenter.tool_probability(segmentation, self.tool_name)
        keypoints = self.oct_keypoint_extractor.extract(forceps_mask_native, cannula_mask_native)

        native_height, native_width = tool_mask_native.shape
        resample_height, resample_width = self.oct_resample_shape
        tool_mask_working = np.fliplr(cv2.resize(
            tool_mask_native.astype(np.uint8), (resample_width, resample_height), interpolation=cv2.INTER_NEAREST,
        ).astype(bool))
        # INTER_LINEAR here (not _NEAREST like the boolean mask above): this stays
        # a continuous probability, so smooth resampling is the correct choice,
        # not just an arbitrary pick -- see gradient_refinement.py for why that
        # continuity is what makes the whole refinement stage possible at all.
        tool_probability_working = np.fliplr(cv2.resize(
            tool_probability_native.astype(np.float32), (resample_width, resample_height),
            interpolation=cv2.INTER_LINEAR,
        ))
        scale_xy = np.array([resample_width / native_width, resample_height / native_height])
        diagnostics = {
            "native_mask": tool_mask_native, "native_shape": (native_height, native_width),
            "resample_scale_xy": scale_xy, "tool_probability": tool_probability_working,
        }
        return PrecomputedModality(
            segmentation=segmentation, tool_mask=tool_mask_working, keypoints=keypoints, diagnostics=diagnostics,
        )

    def _finish_oct(
        self, precomputed: PrecomputedModality, tip_definer: TipDefiner, ray_estimator: RayEstimator,
    ) -> ModalityResult:
        native_mask = precomputed.diagnostics["native_mask"]
        tip_native = tip_definer.define(precomputed.keypoints, native_mask)
        if not tip_native.success:
            return ModalityResult(
                segmentation=precomputed.segmentation, tool_mask=precomputed.tool_mask,
                keypoints=precomputed.keypoints, tip=tip_native, ray=None, diagnostics=precomputed.diagnostics,
            )

        _, resample_width = self.oct_resample_shape
        scale_xy = precomputed.diagnostics["resample_scale_xy"]

        def to_working(point_native: np.ndarray) -> np.ndarray:
            resized = point_native * scale_xy
            return np.array([resample_width - 1 - resized[0], resized[1]])

        tip = replace(tip_native, point=to_working(tip_native.point))
        ray = ray_estimator.estimate(precomputed.tool_mask, tip.point)
        return ModalityResult(
            segmentation=precomputed.segmentation, tool_mask=precomputed.tool_mask,
            keypoints=precomputed.keypoints, tip=tip, ray=ray, diagnostics=precomputed.diagnostics,
        )

    @staticmethod
    def _compose_source_homography(cf_result: ModalityResult, oct_result: ModalityResult, fit) -> np.ndarray:
        """Kept for backward compatibility -- delegates to the module-level
        ``compose_source_homography`` (same function, now also reusable
        without a ``ToolKeypointRegistrationPipeline`` instance)."""
        return compose_source_homography(cf_result, oct_result, fit.homography)
