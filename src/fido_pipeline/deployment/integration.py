"""Development harness for testing trained segmenters through registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from fido_pipeline.data import FidoCase, FidoDataset
from fido_pipeline.evaluation import FidoHomographyEvaluator, HomographyEvaluationResult
from fido_pipeline.mask_registration import MaskPair, MaskRegistrationResult
from fido_pipeline.training import RawMicroscopeAnnotationReader

from .bundle import SubmissionBundleBuilder
from .factory import SubmissionPipelineFactory
from .models import FidoPipelineResult


@dataclass(frozen=True, slots=True)
class IntegrationTestResult:
    case: FidoCase
    prediction: FidoPipelineResult
    evaluation: HomographyEvaluationResult
    ground_truth_pair: MaskPair | None = None
    ground_truth_registration: MaskRegistrationResult | None = None
    ground_truth_mask_evaluation: HomographyEvaluationResult | None = None


class TrainedPipelineIntegrationTester:
    """Load two run directories once and inspect held-out cases by index."""

    def __init__(
        self,
        *,
        raw_root: str | Path,
        fundus_run: str | Path,
        oct_run: str | Path,
        roma_repository: str | Path,
        fundus_architecture: str = "fundus_high_resolution",
        oct_architecture: str = "oct_legacy_square",
        oct_class_mapping: Mapping[str, str] | None = None,
        scenario: str = "Scenario_10",
        maximum_cases: int = 10,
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
        self.references = references[: int(maximum_cases)]
        configuration = {
            "registration_recipe": recipe,
            "oct_class_mapping": dict(oct_class_mapping or {
                "label_3": "vessels", "label_12": "forceps",
            }),
        }
        bundle = (
            SubmissionBundleBuilder(configuration=configuration)
            .add_fundus(self._checkpoint(fundus_run), architecture=fundus_architecture)
            .add_oct(self._checkpoint(oct_run), architecture=oct_architecture)
            .build()
        )
        self.pipeline = SubmissionPipelineFactory(
            roma_repository=roma_repository, device=device,
        ).from_bundle(bundle)
        self.evaluator = FidoHomographyEvaluator(maximum_auc_threshold_px=20)
        self.run_ground_truth_registration = bool(run_ground_truth_registration)
        self.oct_class_mapping = dict(configuration["oct_class_mapping"])
        self.output_class_names = tuple(configuration.get(
            "output_class_names",
            ("vessels", "ilm", "forceps", "endoilluminator", "cannula"),
        ))

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(reference.case_id for reference in self.references)

    def run(self, index: int = 0) -> IntegrationTestResult:
        reference = self.references[index]
        case = self.dataset.load(reference)
        prediction = self.pipeline.predict(case.oct_volume, case.microscope_image)
        if case.ground_truth is None:
            raise ValueError(f"case {case.case_id} has no Task-2 ground truth")
        evaluation = self.evaluator.evaluate(
            prediction.homography, reference_homography=case.ground_truth,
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
        )

    def run_all(self) -> tuple[IntegrationTestResult, ...]:
        return tuple(self.run(index) for index in range(len(self.references)))

    @staticmethod
    def summary(result: IntegrationTestResult) -> dict:
        registration = result.prediction.registration
        return {
            "case_id": result.case.case_id,
            "success": result.prediction.success,
            "mean_corner_error_px": result.evaluation.mean_corner_error_px,
            "fido_auc": result.evaluation.fido_auc,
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
            moving[self.output_class_names.index(target_name)] = cv2.resize(
                native, (512, 512), interpolation=cv2.INTER_NEAREST,
            )
        return MaskPair(
            fixed=fixed, moving=moving, class_names=self.output_class_names,
            case_id=case.case_id, metadata={"source": "native_ground_truth_masks"},
        )

    @staticmethod
    def _checkpoint(run: str | Path) -> Path:
        path = Path(run)
        if path.is_file():
            return path
        for name in ("best.pt", "final.pt", "latest.pt"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"no best.pt, final.pt, or latest.pt below {path}")


class PipelineIntegrationVisualizer:
    """One-call qualitative inspection of masks, matches and final footprint."""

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
        figure.suptitle(
            f"{summary['case_id']} | error={summary['mean_corner_error_px']:.2f}px | "
            f"AUC={summary['fido_auc']:.3f} | time={summary['runtime_seconds']:.2f}s"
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
