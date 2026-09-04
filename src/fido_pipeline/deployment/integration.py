"""Development harness for testing trained segmenters through registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from fido_pipeline.data import FidoCase, FidoDataset
from fido_pipeline.evaluation import FidoHomographyEvaluator, HomographyEvaluationResult
from fido_pipeline.benchmarking import RecipeRegistry, RecipeSpecification
from fido_pipeline.enface import ProjectionGenerator, ProjectionSpec
from fido_pipeline.mask_registration import MaskPair, MaskRegistrationResult
from fido_pipeline.training import RawMicroscopeAnnotationReader
from fido_pipeline.visualization import CorrespondenceVisualizer

from .bundle import SubmissionBundleBuilder, resolve_checkpoint
from .factory import SubmissionPipelineFactory
from .models import FidoPipelineResult
from .pipeline import FidoRegistrationPipeline


@dataclass(frozen=True, slots=True)
class IntegrationTestResult:
    case: FidoCase
    prediction: FidoPipelineResult
    evaluation: HomographyEvaluationResult
    ground_truth_pair: MaskPair | None = None
    ground_truth_registration: MaskRegistrationResult | None = None
    ground_truth_mask_evaluation: HomographyEvaluationResult | None = None
    roma_initial_evaluation: HomographyEvaluationResult | None = None


@dataclass(frozen=True, slots=True)
class SegmentationTestResult:
    """Cached model outputs that can be registered with multiple recipes."""
    case: FidoCase
    reference: object
    fundus_mask: object
    oct_mask: object


class TrainedPipelineIntegrationTester:
    """Load two run directories once and inspect held-out cases by index."""

    def __init__(
        self,
        *,
        raw_root: str | Path,
        # A fully pre-built pipeline (e.g. FidoPipelineRecipe.build_pipeline())
        # -- when given, every run/architecture/checkpoint/postprocessing
        # argument below is ignored entirely and this is used as-is. This is
        # the recommended way to construct the tester when you want every
        # pipeline step visible/editable in one recipe object rather than
        # passed as separate keyword arguments here.
        pipeline: FidoRegistrationPipeline | None = None,
        fundus_run: str | Path | None = None,
        oct_run: str | Path | None = None,
        fundus_vessel_run: str | Path | None = None,
        fundus_tools_run: str | Path | None = None,
        oct_vessel_run: str | Path | None = None,
        oct_tools_run: str | Path | None = None,
        roma_repository: str | Path,
        # None auto-infers the architecture (model class + backbone/
        # global_context/stem/activation) from each run's own run.json --
        # pass an explicit "fundus_high_resolution"-style string only to
        # override that inference.
        fundus_architecture: str | None = None,
        oct_architecture: str | None = None,
        fundus_vessel_architecture: str | None = None,
        fundus_tools_architecture: str | None = None,
        oct_vessel_architecture: str | None = None,
        oct_tools_architecture: str | None = None,
        # "best" (best.pt), "ema" (final_ema.pt), or "auto" (historical
        # best/final/latest fallback), independently per category.
        fundus_checkpoint: str = "best",
        oct_checkpoint: str = "best",
        fundus_vessel_checkpoint: str = "best",
        fundus_tools_checkpoint: str = "best",
        oct_vessel_checkpoint: str = "best",
        oct_tools_checkpoint: str = "best",
        # "object_consistency" (dilate/connected-component/majority-class,
        # the historical default) or "passthrough" (raw independent
        # per-class thresholds, no tool-identity arbitration at all).
        postprocessing: str = "object_consistency",
        keep_largest_component: bool = False,
        oct_class_mapping: Mapping[str, str] | None = None,
        scenario: str = "Scenario_10",
        maximum_cases: int = 10,
        case_ids: Sequence[str] | None = None,
        case_indices: Sequence[int] | None = None,
        random_case_count: int | None = None,
        random_seed: int = 0,
        recipe: str = "hpo_winner_auc06740",
        device: str = "auto",
        run_ground_truth_registration: bool = True,
    ) -> None:
        self.dataset = FidoDataset(raw_root)
        references = tuple(
            reference for reference in self.dataset.references
            if reference.scenario.lower() == scenario.lower()
        )
        if not references:
            raise ValueError(f"no cases found for held-out scenario {scenario!r}")
        selection_modes = sum(value is not None for value in (
            case_ids, case_indices, random_case_count,
        ))
        if selection_modes > 1:
            raise ValueError(
                "use only one of case_ids, case_indices, or random_case_count"
            )
        if case_ids is not None:
            by_id = {reference.case_id: reference for reference in references}
            unknown = tuple(case_id for case_id in case_ids if case_id not in by_id)
            if unknown:
                raise ValueError(f"case IDs are absent from {scenario}: {unknown}")
            self.references = tuple(by_id[case_id] for case_id in dict.fromkeys(case_ids))
        elif case_indices is not None:
            indices = tuple(dict.fromkeys(int(index) for index in case_indices))
            invalid = tuple(index for index in indices if not 0 <= index < len(references))
            if invalid:
                raise IndexError(
                    f"scenario indices out of range 0..{len(references) - 1}: {invalid}"
                )
            self.references = tuple(references[index] for index in indices)
        elif random_case_count is not None:
            count = min(max(int(random_case_count), 1), len(references))
            indices = np.random.default_rng(random_seed).choice(
                len(references), size=count, replace=False,
            )
            self.references = tuple(references[int(index)] for index in indices)
        else:
            self.references = references[: int(maximum_cases)]
        oct_class_mapping = dict(oct_class_mapping or {
            "vessels": "vessels", "ilm": "ilm", "forceps": "forceps",
            "endoilluminator": "endoilluminator", "cannula": "cannula",
        })
        output_class_names = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            configuration = {
                "registration_recipe": recipe,
                "postprocessing": postprocessing,
                "keep_largest_component": keep_largest_component,
                "oct_class_mapping": dict(oct_class_mapping or {
                    "label_3": "vessels", "label_12": "forceps",
                }),
            }
            specialist_runs = (
                fundus_vessel_run, fundus_tools_run, oct_vessel_run, oct_tools_run,
            )
            if any(value is not None for value in specialist_runs):
                if not all(value is not None for value in specialist_runs):
                    raise ValueError("all four specialist run directories are required")
                configuration["oct_class_mapping"] = oct_class_mapping
                builder = SubmissionBundleBuilder(configuration=configuration)
                builder.add_fundus(
                    resolve_checkpoint(fundus_vessel_run, fundus_vessel_checkpoint),
                    architecture=fundus_vessel_architecture,
                ).add_fundus(
                    resolve_checkpoint(fundus_tools_run, fundus_tools_checkpoint),
                    architecture=fundus_tools_architecture,
                ).add_oct(
                    resolve_checkpoint(oct_vessel_run, oct_vessel_checkpoint),
                    architecture=oct_vessel_architecture,
                ).add_oct(
                    resolve_checkpoint(oct_tools_run, oct_tools_checkpoint),
                    architecture=oct_tools_architecture,
                )
                bundle = builder.build()
            else:
                if fundus_run is None or oct_run is None:
                    raise ValueError(
                        "provide pipeline=, or fundus_run and oct_run, or all four specialist runs"
                    )
                bundle = (
                    SubmissionBundleBuilder(configuration=configuration)
                    .add_fundus(
                        resolve_checkpoint(fundus_run, fundus_checkpoint), architecture=fundus_architecture,
                    )
                    .add_oct(
                        resolve_checkpoint(oct_run, oct_checkpoint), architecture=oct_architecture,
                    )
                    .build()
                )
            self.pipeline = SubmissionPipelineFactory(
                roma_repository=roma_repository, device=device,
            ).from_bundle(bundle)
            output_class_names = tuple(configuration.get("output_class_names", output_class_names))
        self.roma_repository = Path(roma_repository)
        self.device = device
        self.evaluator = FidoHomographyEvaluator(maximum_auc_threshold_px=20)
        self.run_ground_truth_registration = bool(run_ground_truth_registration)
        self.oct_class_mapping = oct_class_mapping
        self.output_class_names = output_class_names

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(reference.case_id for reference in self.references)

    def run(self, index: int = 0) -> IntegrationTestResult:
        segmented = self.segment(index)
        return self.register(segmented)

    def segment(self, index: int = 0) -> SegmentationTestResult:
        """Run and retain the expensive segmentation stage only."""
        reference = self.references[index]
        case = self.dataset.load(reference)
        fundus, oct_mask = self.pipeline.segment(case.oct_volume, case.microscope_image)
        return SegmentationTestResult(case, reference, fundus, oct_mask)

    def segment_case(self, case_id: str) -> SegmentationTestResult:
        try:
            index = self.case_ids.index(case_id)
        except ValueError as error:
            raise KeyError(f"case is not in this tester selection: {case_id}") from error
        return self.segment(index)

    def set_registration_recipe(self, specification: RecipeSpecification) -> None:
        """Replace only mask registration; loaded segmentation models are retained."""
        self.pipeline.registration_pipeline = RecipeRegistry((specification,)).build(
            specification.name,
            roma_repository=self.roma_repository,
            device=self.device,
        )

    @property
    def registration_recipe(self) -> dict:
        return dict(getattr(
            self.pipeline.registration_pipeline, "benchmark_specification", {},
        ))

    def register(self, segmented: SegmentationTestResult) -> IntegrationTestResult:
        reference, case = segmented.reference, segmented.case
        prediction = self.pipeline.register_masks(segmented.fundus_mask, segmented.oct_mask)
        if case.ground_truth is None:
            raise ValueError(f"case {case.case_id} has no Task-2 ground truth")
        evaluation = self.evaluator.evaluate(
            prediction.homography, reference_homography=case.ground_truth,
        )
        roma_initial_evaluation = None
        registration = prediction.registration
        if registration is not None and registration.initial is not None:
            initial_source_homography = (
                np.linalg.inv(prediction.fundus_mask.source_to_mask)
                @ registration.initial.homography
                @ prediction.oct_mask.source_to_mask
            )
            initial_source_homography /= initial_source_homography[2, 2]
            roma_initial_evaluation = self.evaluator.evaluate(
                initial_source_homography, reference_homography=case.ground_truth,
            )
        ground_truth_pair = ground_truth_registration = ground_truth_evaluation = None
        if self.run_ground_truth_registration:
            ground_truth_pair = self._ground_truth_pair(reference, case)
            ground_truth_registration = self.pipeline.registration_pipeline.register(ground_truth_pair)
            normalized_homography = (
                np.linalg.inv(prediction.fundus_mask.source_to_mask)
                @ ground_truth_registration.homography
                @ prediction.oct_mask.source_to_mask
            )
            normalized_homography /= normalized_homography[2, 2]
            ground_truth_evaluation = self.evaluator.evaluate(
                normalized_homography, reference_homography=case.ground_truth,
            )
        return IntegrationTestResult(
            case, prediction, evaluation, ground_truth_pair,
            ground_truth_registration, ground_truth_evaluation,
            roma_initial_evaluation,
        )

    def run_all(self) -> tuple[IntegrationTestResult, ...]:
        return tuple(self.run(index) for index in range(len(self.references)))

    def run_case(self, case_id: str) -> IntegrationTestResult:
        """Run one explicitly selected case without positional-index guessing."""
        try:
            index = self.case_ids.index(case_id)
        except ValueError as error:
            raise KeyError(f"case is not in this tester selection: {case_id}") from error
        return self.run(index)

    @staticmethod
    def summary(result: IntegrationTestResult) -> dict:
        registration = result.prediction.registration
        return {
            "case_id": result.case.case_id,
            "success": result.prediction.success,
            "roma_initial_mean_corner_error_px": (
                None if result.roma_initial_evaluation is None
                else result.roma_initial_evaluation.mean_corner_error_px
            ),
            "roma_initial_fido_auc": (
                None if result.roma_initial_evaluation is None
                else result.roma_initial_evaluation.fido_auc
            ),
            "refined_mean_corner_error_px": result.evaluation.mean_corner_error_px,
            "refined_fido_auc": result.evaluation.fido_auc,
            # Backward-compatible aliases always refer to the final result.
            "mean_corner_error_px": result.evaluation.mean_corner_error_px,
            "fido_auc": result.evaluation.fido_auc,
            "refinement_error_improvement_px": (
                None if result.roma_initial_evaluation is None else
                result.roma_initial_evaluation.mean_corner_error_px
                - result.evaluation.mean_corner_error_px
            ),
            "runtime_seconds": result.prediction.runtime_ms / 1000,
            "fundus_mask_seconds": result.prediction.fundus_mask.runtime_ms / 1000,
            "oct_mask_seconds": result.prediction.oct_mask.runtime_ms / 1000,
            "registration_seconds": None if registration is None else registration.runtime_ms / 1000,
            "roma_median_confidence": (
                None if registration is None or registration.correspondences is None
                else registration.correspondences.diagnostics.get("selected_median_confidence")
            ),
            "ground_truth_mask_error_px": (
                None if result.ground_truth_mask_evaluation is None
                else result.ground_truth_mask_evaluation.mean_corner_error_px
            ),
            "ground_truth_mask_auc": (
                None if result.ground_truth_mask_evaluation is None
                else result.ground_truth_mask_evaluation.fido_auc
            ),
        }

    def _ground_truth_pair(self, reference, case) -> MaskPair:
        annotation = RawMicroscopeAnnotationReader().load(reference)
        fixed = np.zeros(
            (len(self.output_class_names), *annotation.probability.shape[-2:]),
            dtype=np.float32,
        )
        for index, name in enumerate(annotation.class_names):
            if name in self.output_class_names:
                fixed[self.output_class_names.index(name)] = annotation.probability[index]
        paths = tuple(sorted((reference.volume_dir / "Segmentation").glob("*.png")))
        if len(paths) != case.oct_volume.shape[0]:
            raise ValueError(
                f"native OCT labels unavailable for {case.case_id}: "
                f"{len(paths)} label slices for {case.oct_volume.shape[0]} OCT slices"
            )
        slices = []
        for path in paths:
            with Image.open(path) as image:
                slices.append(np.asarray(image.convert("L"), dtype=np.uint8))
        segmentation = np.stack(slices)
        moving = np.zeros((len(self.output_class_names), 512, 512), dtype=np.float32)
        for source_name, target_name in self.oct_class_mapping.items():
            if not source_name.startswith("label_") or target_name not in self.output_class_names:
                continue
            label = int(source_name.removeprefix("label_"))
            native = np.any(segmentation == label, axis=case.geometry.axial_axis).astype(np.float32)
            native = np.fliplr(native)
            moving[self.output_class_names.index(target_name)] = cv2.resize(
                native, (512, 512), interpolation=cv2.INTER_NEAREST,
            )
        return MaskPair(
            fixed=fixed, moving=moving, class_names=self.output_class_names,
            case_id=case.case_id, metadata={"source": "native_ground_truth_masks"},
        )



class PipelineIntegrationVisualizer:
    """One-call qualitative inspection of masks, matches and final footprint."""

    def show_semantic_masks(self, result: IntegrationTestResult, *, figsize=(18, 10)):
        """Inspect both specialist outputs before matching or registration."""
        fundus = result.prediction.fundus_mask
        oct_mask = result.prediction.oct_mask
        if fundus is None or oct_mask is None:
            raise ValueError("both modality masks are required")
        std = ProjectionGenerator(ProjectionSpec("full_std", "std")).generate(result.case).image
        std = np.fliplr(std)
        std = cv2.resize(
            std, (oct_mask.mask.shape[2], oct_mask.mask.shape[1]),
            interpolation=cv2.INTER_LINEAR,
        )
        figure, axes = plt.subplots(2, 3, figsize=figsize)
        vessel_fixed = fundus.class_names.index("vessels")
        vessel_moving = oct_mask.class_names.index("vessels")
        panels = (
            (result.case.microscope_image, "CF input", None, None),
            (fundus.probability[vessel_fixed], "CF vessel probability", "magma", None),
            (self._semantic_color(fundus.mask), "CF predicted classes", None, fundus),
            (std, "OCT STD projection", "gray", None),
            (oct_mask.probability[vessel_moving], "OCT vessel probability", "magma", None),
            (self._semantic_color(oct_mask.mask), "OCT predicted classes", None, oct_mask),
        )
        for axis, (image, title, cmap, semantic) in zip(axes.flat, panels, strict=True):
            axis.imshow(image, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            axis.set_title(title)
            if semantic is not None:
                self._semantic_legend(axis, semantic.mask, semantic.class_names)
            axis.set_axis_off()
        figure.suptitle(result.case.case_id)
        figure.tight_layout()
        plt.show()
        return figure

    def show_segmentations(self, segmented: SegmentationTestResult, *, figsize=(18, 10)):
        """Show cached segmentations before any registration has run."""
        proxy = IntegrationTestResult(
            case=segmented.case,
            prediction=FidoPipelineResult(
                np.eye(3), False, 0.0, segmented.fundus_mask, segmented.oct_mask,
            ),
            evaluation=None,
        )
        return self.show_semantic_masks(proxy, figsize=figsize)

    @staticmethod
    def registration_diagnostics(result: IntegrationTestResult) -> dict:
        """Compact, notebook-friendly account of every registration stage."""
        registration = result.prediction.registration
        if registration is None:
            return {"registration": "unavailable"}
        raw = registration.correspondences
        filtered = registration.filtered_correspondences
        initial = registration.initial
        return {
            "success": registration.success,
            "method": registration.method,
            "runtime_seconds": registration.runtime_ms / 1000,
            "raw_correspondences": 0 if raw is None else len(raw.confidence),
            "raw_median_confidence": None if raw is None else float(np.median(raw.confidence)),
            "filtered_correspondences": 0 if filtered is None else len(filtered.confidence),
            "filtered_median_confidence": (
                None if filtered is None else float(np.median(filtered.confidence))
            ),
            "initial_inliers": (
                None if initial is None else initial.diagnostics.get("inlier_count")
            ),
            "initial_homography": None if initial is None else initial.homography.tolist(),
            "final_homography": registration.homography.tolist(),
            "mask_evidence_decision": registration.processed_pair.metadata.get(
                "evidence_decision"
            ),
            "evidence_path": registration.processed_pair.metadata.get("evidence_path"),
            "identified_shared_tools": registration.processed_pair.metadata.get(
                "identified_shared_tools", ()
            ),
            "class_presence": registration.processed_pair.metadata.get(
                "bilateral_class_presence", {}
            ),
            "endpoint_evidence_filter": (
                {} if filtered is None else
                filtered.diagnostics.get("endpoint_evidence_filter", {})
            ),
            "fundus_tool_tip_crop": (
                {} if raw is None else raw.diagnostics.get("fundus_tool_tip_crop", {})
            ),
            "diagnostics": registration.diagnostics,
        }

    def show_fundus_tool_crop(self, result: IntegrationTestResult, *, figsize=(12, 5)):
        """Show the full CF matcher representation and the actual RoMa crop."""
        registration = result.prediction.registration
        matches = None if registration is None else registration.correspondences
        if matches is None:
            raise ValueError("RoMa correspondences are unavailable")
        report = matches.diagnostics.get("fundus_tool_tip_crop", {})
        if not report.get("applied"):
            raise ValueError(f"fundus crop was not applied: {report.get('reason', 'unknown')}")
        pair = registration.processed_pair
        fixed = pair.fixed[list(pair.active_class_indices)].max(axis=0)
        x0, y0, x1, y1 = report["crop_xyxy_full"]
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        axes[0].imshow(fixed, cmap="gray")
        axes[0].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="yellow", linewidth=2)
        tip_x, tip_y = report["tip_xy_full"]
        axes[0].scatter([tip_x], [tip_y], color="red", s=35)
        entry_x, entry_y = report["entry_xy_full"]
        axis_x, axis_y = report["tool_axis_xy"]
        axes[0].scatter([entry_x], [entry_y], color="cyan", s=35)
        length = max(x1 - x0, y1 - y0) * .35
        axes[0].arrow(
            entry_x, entry_y, axis_x * length, axis_y * length,
            color="cyan", width=1.5, head_width=12, length_includes_head=True,
        )
        axes[0].set_title(
            f"Full CF · {report['identified_tool']} · cyan entry→red farthest tip"
        )
        axes[1].imshow(fixed[y0:y1, x0:x1], cmap="gray")
        axes[1].set_title(f"Actual RoMa fixed input · {y1-y0}×{x1-x0}")
        for axis in axes:
            axis.set_axis_off()
        figure.tight_layout()
        plt.show()
        return figure

    def show_correspondences(
        self, result: IntegrationTestResult, *, stage="raw", count=150,
        selection="quality", confidence_threshold=None, point_size=18.0,
        show_lines=True, line_width=0.6, color_by="confidence",
        colormap="turbo", alpha=0.75, figure_size=(16, 7), seed=0,
    ):
        """Configurable RoMa view for raw or post-filter correspondences."""
        registration = result.prediction.registration
        if registration is None:
            raise ValueError("registration has not run")
        if stage not in {"raw", "filtered"}:
            raise ValueError("stage must be 'raw' or 'filtered'")
        matches = (
            registration.correspondences if stage == "raw"
            else registration.filtered_correspondences
        )
        if matches is None:
            raise ValueError(f"{stage} correspondences are unavailable")
        provider = result.prediction.registration.processed_pair
        recipe_provider = getattr(self, "_registration_pipeline", None)
        # Binary union is the current winning representation. Rendering the
        # processed active classes preserves the exact RoMa coordinate frames.
        fixed = provider.fixed[list(provider.active_class_indices)].max(axis=0)
        moving = provider.moving[list(provider.active_class_indices)].max(axis=0)
        return CorrespondenceVisualizer(fixed, moving, matches).show(
            count=count, selection=selection,
            confidence_threshold=confidence_threshold, point_size=point_size,
            show_lines=show_lines, line_width=line_width, color_by=color_by,
            colormap=colormap, alpha=alpha, figure_size=figure_size, seed=seed,
            fixed_title=f"Fundus mask · RoMa {stage}",
            moving_title=f"OCT mask · RoMa {stage}",
        )

    def show_confidence_distribution(self, result: IntegrationTestResult, *, bins=40, figsize=(10, 4)):
        """Compare RoMa confidences before and after recipe filtering."""
        registration = result.prediction.registration
        if registration is None or registration.correspondences is None:
            raise ValueError("raw RoMa correspondences are unavailable")
        raw = registration.correspondences.confidence
        filtered = registration.filtered_correspondences
        kept = np.asarray([]) if filtered is None else filtered.confidence
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        axes[0].hist(raw, bins=bins, alpha=.8, label=f"raw n={len(raw)}")
        axes[0].hist(kept, bins=bins, alpha=.8, label=f"filtered n={len(kept)}")
        axes[0].set(xlabel="RoMa confidence", ylabel="count", title="Confidence distribution")
        axes[0].legend()
        ordered = np.sort(raw)[::-1]
        axes[1].plot(np.arange(len(ordered)) / max(len(ordered), 1), ordered)
        axes[1].axvline(len(kept) / max(len(raw), 1), color="tab:red", linestyle="--")
        axes[1].set(xlabel="top fraction", ylabel="confidence", title="Ranked raw matches")
        figure.tight_layout()
        plt.show()
        return figure

    def show_tta_trials(
        self, result: IntegrationTestResult, *, sort_by="trial", figsize=(14, 5),
    ):
        """Display every RoMa TTA hypothesis and the median-selected winner."""
        registration = result.prediction.registration
        matches = None if registration is None else registration.correspondences
        if matches is None:
            raise ValueError("RoMa correspondences are unavailable")
        reports = [dict(item) for item in matches.diagnostics.get("tta_candidates", ())]
        if not reports:
            raise ValueError("this correspondence provider has no TTA reports")
        selected = matches.diagnostics.get("selected_augmentation")
        for report in reports:
            report["selected"] = report["name"] == selected
            report["runtime_seconds"] = report.pop("runtime_ms") / 1000
        if sort_by == "median":
            reports.sort(key=lambda item: item["median_confidence"], reverse=True)
        elif sort_by != "trial":
            raise ValueError("sort_by must be 'trial' or 'median'")

        names = [item["name"] for item in reports]
        medians = [item["median_confidence"] for item in reports]
        means = [item["mean_confidence"] for item in reports]
        colors = ["tab:green" if item["selected"] else "tab:blue" for item in reports]
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        positions = np.arange(len(reports))
        axes[0].bar(positions, medians, color=colors, alpha=.85, label="median")
        axes[0].plot(positions, means, "o--", color="tab:orange", label="mean")
        axes[0].set(ylabel="confidence", title=f"RoMa TTA trials · selected={selected}")
        axes[0].legend()
        axes[1].bar(positions, [item["count_above_080"] for item in reports], label=">= 0.80")
        axes[1].bar(
            positions, [item["count_above_090"] for item in reports],
            label=">= 0.90", alpha=.8,
        )
        axes[1].set(ylabel="matches", title="High-confidence correspondences")
        axes[1].legend()
        for axis in axes:
            axis.set_xticks(positions, names, rotation=45, ha="right")
            axis.grid(axis="y", alpha=.2)
        figure.tight_layout()
        plt.show()
        return reports, figure

    def show(
        self, result: IntegrationTestResult, *, maximum_matches: int = 100,
        show_ground_truth: bool = True, figsize=(22, 11),
    ):
        prediction = result.prediction
        fundus = prediction.fundus_mask
        oct_mask = prediction.oct_mask
        if fundus is None or oct_mask is None:
            raise ValueError("the pipeline failed before both masks were generated")
        fixed = fundus.mask.max(axis=0).astype(np.float32)
        moving = oct_mask.mask.max(axis=0).astype(np.float32)
        height, width = fixed.shape
        registration = prediction.registration
        mask_h = np.eye(3) if registration is None else registration.homography
        warped = cv2.warpPerspective(moving, mask_h, (width, height))
        overlay = self._rgb(result.case.microscope_image, (height, width))
        overlay[..., 0] = np.maximum(overlay[..., 0], warped)
        overlay[..., 1] = np.maximum(overlay[..., 1], fixed * .7)

        columns = 5 if show_ground_truth else 3
        figure, axes = plt.subplots(2, columns, figsize=figsize)
        axes[0, 0].imshow(result.case.microscope_image); axes[0, 0].set_title("Fundus input")
        axes[0, 1].imshow(fixed, cmap="gray"); axes[0, 1].set_title("Predicted fundus mask union")
        axes[0, 2].imshow(moving, cmap="gray"); axes[0, 2].set_title("Predicted OCT mask union")
        self._show_correspondences(axes[1, 0], fixed, moving, registration, maximum_matches)
        axes[1, 1].imshow(overlay); axes[1, 1].set_title("Predicted: warped OCT red / fundus green")
        self._show_footprints(axes[1, 2], result)
        if show_ground_truth:
            if result.ground_truth_pair is None:
                raise ValueError(
                    "ground-truth results are absent; set "
                    "run_ground_truth_registration=True on the tester"
                )
            gt_fixed = result.ground_truth_pair.fixed.max(axis=0)
            gt_moving = result.ground_truth_pair.moving.max(axis=0)
            axes[0, 3].imshow(gt_fixed, cmap="gray")
            axes[0, 3].set_title("Ground-truth fundus mask union")
            axes[0, 4].imshow(gt_moving, cmap="gray")
            axes[0, 4].set_title("Ground-truth OCT mask union")
            gt_h = result.ground_truth_registration.homography
            gt_warped = cv2.warpPerspective(gt_moving, gt_h, (gt_fixed.shape[1], gt_fixed.shape[0]))
            gt_overlay = self._rgb(result.case.microscope_image, gt_fixed.shape)
            gt_overlay[..., 0] = np.maximum(gt_overlay[..., 0], gt_warped)
            gt_overlay[..., 1] = np.maximum(gt_overlay[..., 1], gt_fixed * .7)
            axes[1, 3].imshow(gt_overlay)
            gt_error = result.ground_truth_mask_evaluation.mean_corner_error_px
            axes[1, 3].set_title(f"Ground-truth masks overlay | error={gt_error:.2f}px")
            self._show_correspondences(
                axes[1, 4], gt_fixed, gt_moving,
                result.ground_truth_registration, maximum_matches,
                title="Ground-truth-mask RoMa correspondences",
            )
        for axis in axes.flat:
            axis.set_axis_off()
        summary = TrainedPipelineIntegrationTester.summary(result)
        roma_error = summary["roma_initial_mean_corner_error_px"]
        roma_text = "n/a" if roma_error is None else f"{roma_error:.2f}"
        figure.suptitle(
            f"{summary['case_id']} | RoMa={roma_text}px "
            f"→ refined={summary['refined_mean_corner_error_px']:.2f}px | "
            f"AUC={summary['refined_fido_auc']:.3f} | time={summary['runtime_seconds']:.2f}s"
        )
        figure.tight_layout()
        plt.show()
        return figure

    @staticmethod
    def _show_correspondences(
        axis, fixed, moving, registration, maximum,
        title="Filtered predicted-mask RoMa correspondences",
    ):
        # The matcher legitimately receives a 1024x1024 fundus mask and a
        # 512x512 OCT mask. Keep both coordinate systems unchanged and pad the
        # smaller image; resizing here would invalidate the match coordinates.
        fixed_height, fixed_width = fixed.shape
        moving_height, moving_width = moving.shape
        canvas = np.zeros(
            (max(fixed_height, moving_height), fixed_width + moving_width),
            dtype=np.float32,
        )
        canvas[:fixed_height, :fixed_width] = fixed
        canvas[:moving_height, fixed_width:] = moving
        axis.imshow(canvas, cmap="gray")
        axis.set_title(title)
        matches = None if registration is None else registration.filtered_correspondences
        if matches is None or not len(matches.confidence):
            return
        order = np.argsort(matches.confidence)[::-1][:maximum]
        offset = fixed_width
        for index in order:
            first, second = matches.points_fixed[index], matches.points_moving[index]
            axis.plot([first[0], second[0] + offset], [first[1], second[1]], alpha=.35, linewidth=.7)
        axis.scatter(matches.points_fixed[order, 0], matches.points_fixed[order, 1], s=5)
        axis.scatter(matches.points_moving[order, 0] + offset, matches.points_moving[order, 1], s=5)

    @staticmethod
    def _show_footprints(axis, result):
        axis.imshow(result.case.microscope_image)
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
        for matrix, color, label in (
            (result.case.ground_truth, "#00e5a8", "ground truth"),
            (result.prediction.homography, "#ffd43b", "predicted"),
        ):
            points = cv2.perspectiveTransform(corners[None], np.asarray(matrix, np.float64))[0]
            points = np.vstack((points, points[0]))
            axis.plot(points[:, 0], points[:, 1], color=color, linewidth=2, label=label)
        axis.set_title("Official unit-square footprints")
        axis.legend()

    @staticmethod
    def _rgb(image, shape):
        height, width = shape
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return resized[..., :3].astype(np.float32) / 255.

    @staticmethod
    def _semantic_color(mask):
        colors = PipelineIntegrationVisualizer._SEMANTIC_COLORS
        result = np.zeros((*mask.shape[-2:], 3), np.float32)
        for index in range(min(mask.shape[0], len(colors))):
            result[mask[index]] = colors[index]
        return result

    _SEMANTIC_COLORS = np.asarray([
            (1., .2, .2), (.2, 1., .3), (.2, .55, 1.),
            (1., .75, .15), (.85, .25, 1.),
        ], np.float32)

    @classmethod
    def _semantic_legend(cls, axis, mask, class_names):
        """Label the semantic palette and report which classes are present."""
        handles = []
        for index, name in enumerate(class_names[:len(cls._SEMANTIC_COLORS)]):
            pixels = int(np.count_nonzero(mask[index]))
            handles.append(Patch(
                facecolor=cls._SEMANTIC_COLORS[index],
                edgecolor="white",
                label=f"{name}: {pixels:,} px" if pixels else f"{name}: absent",
            ))
        axis.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0, fontsize=8, framealpha=.9,
        )
