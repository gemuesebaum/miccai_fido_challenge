"""Infer scenario-specific native-OCT to microscope semantic label mappings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fido_pipeline.data import FidoDataset

from .annotations import RawMicroscopeAnnotationReader
from .targets import OCTTargetGenerator


@dataclass(frozen=True)
class OCTSemanticMappingConfiguration:
    minimum_containment: float = .35
    minimum_margin: float = .10
    minimum_winner_agreement: float = .60
    minimum_frames: int = 3
    cf_dilation_px: int = 0


class OCTSemanticMappingEstimator:
    """Map native integer labels by their containment in projected CF classes.

    Background is never a candidate. Labels without convincing semantic
    evidence are explicitly marked ``unmapped`` rather than forced to a class.
    """

    def __init__(
        self,
        raw_root: str | Path,
        configuration: OCTSemanticMappingConfiguration | None = None,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.configuration = configuration or OCTSemanticMappingConfiguration()
        self.raw = FidoDataset(self.raw_root)
        self.annotations = RawMicroscopeAnnotationReader()
        self.generator = OCTTargetGenerator(horizontal_mirror=True)

    def estimate(self, *, progress_interval: int = 50) -> dict:
        class_names = self.annotations.class_names
        accumulators: dict[tuple[str, int], dict] = defaultdict(
            lambda: {
                "native_pixels": 0,
                "intersections": np.zeros(len(class_names), np.int64),
                "frames_present": 0,
                "frame_winners": np.zeros(len(class_names), np.int64),
                "case_ids": [],
            }
        )
        eligible = tuple(
            reference for reference in self.raw.references
            if self.annotations.available(reference) and self._segmentation_paths(reference)
        )
        processed = 0
        for reference in eligible:
            _, homography = self.raw._load_numerical(reference.numerical_path)
            if homography is None:
                continue
            segmentation = self._load_segmentation(reference)
            native_shape = (segmentation.shape[0], segmentation.shape[2])
            annotation = self.annotations.load(reference)
            projected = self.generator.generate(
                case_id=reference.case_id,
                microscope_probability=annotation.probability,
                normalized_oct_to_microscope=homography,
                native_shape=native_shape,
                class_names=annotation.class_names,
            )
            projected_masks = projected.probability >= .5
            if self.configuration.cf_dilation_px > 0:
                radius = self.configuration.cf_dilation_px
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1),
                )
                projected_masks = np.stack([
                    cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
                    for mask in projected_masks
                ])
            valid = projected.valid[0] >= .5
            label_ids = tuple(int(value) for value in np.unique(segmentation) if value != 0)
            for label_id in label_ids:
                native = np.any(segmentation == label_id, axis=1) & valid
                support = int(native.sum())
                if support == 0:
                    continue
                intersections = np.asarray(
                    [(native & mask).sum() for mask in projected_masks], np.int64,
                )
                record = accumulators[(reference.scenario, label_id)]
                record["native_pixels"] += support
                record["intersections"] += intersections
                record["frames_present"] += 1
                record["frame_winners"][int(np.argmax(intersections))] += 1
                record["case_ids"].append(reference.case_id)
            processed += 1
            if progress_interval > 0 and (
                processed % progress_interval == 0 or processed == len(eligible)
            ):
                print(
                    f"[mapping] {processed}/{len(eligible)} last={reference.case_id}",
                    flush=True,
                )

        scenarios: dict[str, dict] = {}
        for (scenario, label_id), record in sorted(accumulators.items()):
            support = int(record["native_pixels"])
            intersections = record["intersections"]
            containment = intersections.astype(np.float64) / max(support, 1)
            order = np.argsort(containment)[::-1]
            winner, runner_up = int(order[0]), int(order[1])
            frames = int(record["frames_present"])
            agreement = float(record["frame_winners"][winner] / max(frames, 1))
            margin = float(containment[winner] - containment[runner_up])
            reasons = []
            cfg = self.configuration
            if frames < cfg.minimum_frames:
                reasons.append("insufficient_frames")
            if containment[winner] < cfg.minimum_containment:
                reasons.append("low_containment")
            if margin < cfg.minimum_margin:
                reasons.append("ambiguous_overlap")
            if agreement < cfg.minimum_winner_agreement:
                reasons.append("inconsistent_frame_winner")
            selected = None if reasons else class_names[winner]
            scenarios.setdefault(scenario, {})[str(label_id)] = {
                "selected_class": selected,
                "status": "mapped" if selected is not None else "unmapped",
                "rejection_reasons": reasons,
                "best_candidate": class_names[winner],
                "containment": {
                    name: float(value) for name, value in zip(
                        class_names, containment, strict=True,
                    )
                },
                "intersection_pixels": {
                    name: int(value) for name, value in zip(
                        class_names, intersections, strict=True,
                    )
                },
                "native_valid_pixels": support,
                "frames_present": frames,
                "winner_agreement": agreement,
                "top_two_margin": margin,
                "example_case_ids": record["case_ids"][:10],
            }
        return {
            "schema_version": 1,
            "method": "native_label_containment_in_gt_homography_projected_cf_masks",
            "background_is_candidate": False,
            "configuration": asdict(self.configuration),
            "processed_cases": processed,
            "cf_class_names": list(class_names),
            "scenario_mappings": scenarios,
        }

    @staticmethod
    def save(result: dict, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return destination

    @staticmethod
    def _segmentation_paths(reference) -> tuple[Path, ...]:
        return tuple(sorted((reference.volume_dir / "Segmentation").glob("*.png")))

    def _load_segmentation(self, reference) -> np.ndarray:
        paths = self._segmentation_paths(reference)
        slices = []
        for path in paths:
            with Image.open(path) as image:
                slices.append(np.asarray(image.convert("L"), dtype=np.uint8))
        return np.stack(slices)
