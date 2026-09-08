"""Forceps-specific bilateral anchor and mask-PCA registration experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from fido_pipeline.evaluation import FidoHomographyEvaluator
from fido_pipeline.training.models import TipJunctionHeatmapConvNeXtUNet

from ..keypoints import ImageKeypointExtractor, MaskKeypointExtractor
from ..pipeline import ToolKeypointRegistrationPipeline, compose_source_homography
from ..results import PipelineResult
from .geometry import modality_geometry
from ..ray import MaskPCAAxisEstimator
from ..registration import TipAxisTverskyRegistrar
from ..segmentation import build_ensemble_segmenters
from ..tip_definition import ForcepsAnchorDefiner

TOOL_NAME = "forceps"
CF_RUN_ID = "tool_keypoints_02__cf"
OCT_RUN_ID = "mask_tip_keypoints_02__oct_tips_junction"
OCT_NATIVE_SHAPE = (128, 512)
OCT_RESAMPLE_SHAPE = (512, 512)


@dataclass(slots=True)
class BilateralForcepsRegistrationPipeline:
    """Select bilateral correspondences and align whole-mask PCA axes."""

    pipeline: ToolKeypointRegistrationPipeline
    last_anchor_strategy: str | None = None

    def precompute(self, case):
        return self.pipeline.precompute(case)

    def geometry(self, precomputed, *, strategy=None):
        """Shared geometry for inspection and registration; no model inference."""
        modalities = (precomputed.cf, precomputed.oct)
        has_tip_means = all(len(value.keypoints.candidate_points("tip")) == 2 for value in modalities)
        if strategy is None:
            strategy = "tip_mean" if has_tip_means else "mask_extreme"
        if strategy not in ("tip_mean", "mask_extreme", "mask_side_mean"):
            raise ValueError(f"unsupported forceps correspondence strategy: {strategy!r}")
        if strategy == "tip_mean" and not has_tip_means:
            raise ValueError("tip_mean requires exactly two predicted tips in both modalities")
        self.last_anchor_strategy = strategy
        results = tuple(
            modality_geometry(cached, modality, strategy, estimator)
            for modality, cached, estimator in (
                ("cf", precomputed.cf, self.pipeline.cf_ray_estimator),
                ("oct", precomputed.oct, self.pipeline.oct_ray_estimator),
            )
        )
        counts = {
            name: {channel: len(value.keypoints.candidate_points(channel))
                   for channel in ("tip", "junction")}
            for name, value in (("cf", precomputed.cf), ("oct", precomputed.oct))
        }
        for result in results:
            result.diagnostics["bilateral_candidate_counts"] = counts
        return results

    def finish(self, precomputed, *, registrar=None, strategy=None):
        cf, oct_result = self.geometry(precomputed, strategy=strategy)
        if not (cf.tip.success and oct_result.tip.success):
            reason = "; ".join(
                f"{name}: {result.tip.reason}"
                for name, result in (("cf", cf), ("oct", oct_result))
                if not result.tip.success
            )
            return PipelineResult(
                precomputed.case_id, TOOL_NAME, False, reason, cf, oct_result,
                None, self.pipeline.fallback_homography.copy(), None,
            )
        fit = (registrar or self.pipeline.registrar).fit(cf, oct_result)
        homography = compose_source_homography(cf, oct_result, fit.homography)
        evaluation = None
        if self.pipeline.evaluator is not None and precomputed.ground_truth is not None:
            evaluation = self.pipeline.evaluator.evaluate(
                homography, reference_homography=precomputed.ground_truth,
            )
        return PipelineResult(
            precomputed.case_id, TOOL_NAME, True, None, cf, oct_result,
            fit, homography, evaluation,
        )

    def compare_anchors(self, precomputed, *, registrar=None):
        """Fit tip means when available, and always fit both mask-derived
        anchors: the single mask-extreme tip and its side-mean fix (see
        ``geometry.bilateral_extreme_tip``)."""
        strategies = []
        if all(len(value.keypoints.candidate_points("tip")) == 2
               for value in (precomputed.cf, precomputed.oct)):
            strategies.append("tip_mean")
        strategies.append("mask_extreme")
        strategies.append("mask_side_mean")
        return {strategy: self.finish(precomputed, registrar=registrar, strategy=strategy)
                for strategy in strategies}

    def run(self, case):
        # Do not fall back to the base pipeline here: its two independent
        # definers could silently choose different anchor types per modality.
        return self.finish(self.precompute(case))


def build_pipeline(
    *, train_root: Path, roma_repository: Path | str = Path("external/romav2"),
    device: torch.device | None = None, provider_device: str = "auto",
    evaluate_against_ground_truth: bool = True,
    erosion_radius_px: int = 1, anchor_slide_bound_px: float = 0.0,
    rotation_range_deg: float = 0.0, tversky_beta: float = 0.5,
) -> BilateralForcepsRegistrationPipeline:
    """Build bilateral correspondence registration with scale-only optimization."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_root = Path(train_root)
    cf_segmenter, oct_segmenter = build_ensemble_segmenters(
        train_root=train_root, cf_output_shape=(1024, 1024), oct_output_shape=OCT_NATIVE_SHAPE,
        roma_repository=roma_repository, device=provider_device,
    )
    cf_keypoints = ImageKeypointExtractor.build(
        train_root / CF_RUN_ID, TipJunctionHeatmapConvNeXtUNet, device,
    )
    oct_keypoints = MaskKeypointExtractor.build(
        train_root / OCT_RUN_ID, TipJunctionHeatmapConvNeXtUNet, device,
        channel_names=("tip", "junction"),
    )
    axis = MaskPCAAxisEstimator(erosion_radius_px=erosion_radius_px)
    base = ToolKeypointRegistrationPipeline(
        tool_name=TOOL_NAME,
        cf_segmenter=cf_segmenter, cf_keypoint_extractor=cf_keypoints,
        cf_tip_definer=ForcepsAnchorDefiner("tip_mean"), cf_ray_estimator=axis,
        oct_segmenter=oct_segmenter, oct_keypoint_extractor=oct_keypoints,
        oct_tip_definer=ForcepsAnchorDefiner("tip_mean"), oct_ray_estimator=axis,
        registrar=TipAxisTverskyRegistrar(
            tversky_alpha=1.0 - tversky_beta, tversky_beta=tversky_beta,
            anchor_slide_bound_px=anchor_slide_bound_px,
            rotation_range_deg=rotation_range_deg,
        ),
        oct_resample_shape=OCT_RESAMPLE_SHAPE,
        evaluator=(
            FidoHomographyEvaluator(maximum_auc_threshold_px=20, pass_thresholds=(10, 20))
            if evaluate_against_ground_truth else None
        ),
    )
    return BilateralForcepsRegistrationPipeline(base)


class ForcepsRegistrationAnalyzer:
    """Notebook-facing facade for selection, execution, and full diagnostics."""

    def __init__(self, *, raw_root, train_root, keypoints_path,
                 roma_repository=Path("external/romav2"), device="auto", **pipeline_options):
        from fido_pipeline.data.fido_dataset import FidoDataset
        from fido_pipeline.training import load_tool_keypoint_records

        self.dataset = FidoDataset(raw_root)
        self.references = {reference.case_id: reference for reference in self.dataset.references}
        self.records = load_tool_keypoint_records(keypoints_path)
        self.pipeline = build_pipeline(
            train_root=Path(train_root), roma_repository=roma_repository,
            provider_device=device, **pipeline_options,
        )

    def case_ids(self, *, scenario: str | None = None, tool_only: bool = True):
        selected = []
        for case_id, record in self.records.items():
            if case_id not in self.references or (scenario and record.get("scenario") != scenario):
                continue
            tools = record.get("tools", {})
            if "forceps" not in tools:
                continue
            if tool_only and any(name in tools for name in ("cannula", "endoilluminator")):
                continue
            selected.append(case_id)
        return tuple(sorted(selected))

    def inspect(self, case_id: str, *, show: bool = True):
        study = self.inspect_axes(case_id, show=show)
        case, precomputed = study["case"], study["precomputed"]
        result = self.pipeline.finish(precomputed)
        print(
            f"{case_id}: success={result.success} | bilateral anchor="
            f"{self.pipeline.last_anchor_strategy}"
        )
        if result.ground_truth_evaluation is not None:
            print(
                f"AUC@20={result.ground_truth_evaluation.fido_auc:.4f} | "
                f"corner error={result.ground_truth_evaluation.mean_corner_error_px:.2f}px"
            )
        elif result.failure_reason:
            print(f"failure: {result.failure_reason}")
        if show:
            from .visualization import plot_overlap, plot_scale_search
            beta = self.pipeline.pipeline.registrar.tversky_beta
            plot_overlap(result, optimized=False, beta=beta)
            plot_scale_search(result)
            plot_overlap(result, optimized=True, beta=beta)
        return {"case": case, "precomputed": precomputed, "result": result}

    def inspect_axes(self, case_id: str, *, show: bool = True):
        """Inspect the bilateral anchor policy and whole-mask PCA axes."""
        case = self.dataset.load(self.references[case_id])
        precomputed = self.pipeline.precompute(case)
        if show:
            from .visualization import plot_predictions
            plot_predictions(precomputed)
        cf, oct_result = self.pipeline.geometry(precomputed)
        anchor_strategy = self.pipeline.last_anchor_strategy
        print(f"correspondence={anchor_strategy} | retained predictions={cf.diagnostics['bilateral_candidate_counts']}")
        modalities = {}
        for modality, result in (("cf", cf), ("oct", oct_result)):
            working_mask = result.tool_mask
            anchor, axis_result = result.tip, result.ray
            modalities[modality] = {
                "anchor": anchor, "axis": axis_result, "mask": working_mask,
                "keypoints": result.keypoints, "diagnostics": result.diagnostics,
            }
            print(
                f"{modality.upper()}: mask_pixels={int(working_mask.sum())} | "
                f"anchor={anchor.source_channel or anchor.reason} | success={anchor.success} | "
                f"whole_mask_axis={axis_result is not None}"
            )

        if show:
            from .visualization import plot_axes
            plot_axes(modalities)
            plot_axes(modalities, with_tip=True)
        return {
            "case": case, "precomputed": precomputed,
            "anchor_strategy": anchor_strategy, "modalities": modalities,
        }


__all__ = [
    "BilateralForcepsRegistrationPipeline", "ForcepsRegistrationAnalyzer", "build_pipeline",
]
