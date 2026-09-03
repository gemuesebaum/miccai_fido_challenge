#!/usr/bin/env python3
"""Precompute canonical visible CF and OCT semantic masks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from fido_pipeline.data import FidoDataset
from fido_pipeline.training import (
    NativeOCTSemanticMapper, OCTClassInspection, OCTTargetGenerator,
    RawMicroscopeAnnotationReader,
)
from fido_pipeline.training.semantic_mask_cache import SemanticMaskCache


def load_native_oct_labels(reference):
    paths = tuple(sorted((reference.volume_dir / "Segmentation").glob("*.png")))
    if not paths:
        return None
    slices = []
    for path in paths:
        with Image.open(path) as image:
            slices.append(np.asarray(image.convert("L"), dtype=np.uint8))
    return np.stack(slices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/processed/semantic_masks_v1"),
    )
    parser.add_argument("--progress-interval", type=int, default=50)
    args = parser.parse_args()

    raw = FidoDataset(args.raw)
    reader = RawMicroscopeAnnotationReader()
    target_generator = OCTTargetGenerator(horizontal_mirror=True)
    oct_mapper = NativeOCTSemanticMapper()
    references = tuple(
        reference for reference in raw.references if reader.available(reference)
    )
    cf_ids, cf_scenarios, cf_masks = [], [], []
    oct_ids, oct_scenarios, oct_masks, oct_diagnostics = [], [], [], {}

    for index, reference in enumerate(references, start=1):
        annotation = reader.load(reference)
        cf_by_name = {
            name: annotation.probability[position] >= .5
            for position, name in enumerate(annotation.class_names)
        }
        cf_tool_union = (
            cf_by_name["forceps"]
            | cf_by_name["endoilluminator"]
            | cf_by_name["cannula"]
        )
        cf_visible_vessels = cf_by_name["vessels"] & ~cf_tool_union
        cf_visible_ilm = cf_by_name["ilm"] & ~cf_tool_union
        cf_masks.append(np.stack((
            cf_visible_vessels, cf_visible_ilm, cf_by_name["forceps"],
            cf_by_name["endoilluminator"], cf_by_name["cannula"],
        )))
        cf_ids.append(reference.case_id); cf_scenarios.append(reference.scenario)

        segmentation = load_native_oct_labels(reference)
        _, homography = raw._load_numerical(reference.numerical_path)
        if segmentation is not None and homography is not None:
            label_ids = tuple(int(value) for value in np.unique(segmentation) if value != 0)
            native_masks = np.stack([
                np.any(segmentation == label, axis=1) for label in label_ids
            ])
            projected = target_generator.generate(
                case_id=reference.case_id,
                microscope_probability=annotation.probability,
                normalized_oct_to_microscope=homography,
                native_shape=tuple(native_masks.shape[-2:]),
                class_names=annotation.class_names,
            )
            inspection = OCTClassInspection(
                case_id=reference.case_id,
                scenario=reference.scenario,
                projection_names=(), projections=np.empty((0, *native_masks.shape[-2:])),
                label_ids=label_ids, masks=native_masks,
                projected_class_names=projected.class_names,
                projected_masks=projected.probability >= .5,
                projected_valid=projected.valid[0] >= .5,
            )
            semantic = oct_mapper.map(inspection)
            oct_ids.append(reference.case_id); oct_scenarios.append(reference.scenario)
            oct_masks.append(semantic.masks)
            oct_diagnostics[reference.case_id] = semantic.diagnostics

        if args.progress_interval > 0 and (
            index % args.progress_interval == 0 or index == len(references)
        ):
            print(
                f"[semantic masks] {index}/{len(references)} "
                f"CF={len(cf_masks)} OCT={len(oct_masks)} last={reference.case_id}",
                flush=True,
            )

    if not cf_masks or not oct_masks:
        raise RuntimeError("no canonical CF/OCT masks were generated")
    cf_array, oct_array = np.stack(cf_masks), np.stack(oct_masks)
    output = args.output
    SemanticMaskCache.save(
        output / "fundus_masks.npz", case_ids=cf_ids, scenarios=cf_scenarios,
        class_names=("vessels", "ilm", "forceps", "endoilluminator", "cannula"),
        masks=cf_array,
    )
    SemanticMaskCache.save(
        output / "oct_masks.npz", case_ids=oct_ids, scenarios=oct_scenarios,
        class_names=NativeOCTSemanticMapper.CLASS_NAMES, masks=oct_array,
    )
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args.raw.resolve()),
        "fundus": {
            "archive": "fundus_masks.npz", "cases": len(cf_ids),
            "shape": list(cf_array.shape),
            "class_names": ["vessels", "ilm", "forceps", "endoilluminator", "cannula"],
            "vessel_rule": "vessels AND NOT (forceps OR endoilluminator OR cannula)",
            "ilm_rule": "ilm AND NOT (forceps OR endoilluminator OR cannula)",
        },
        "oct": {
            "archive": "oct_masks.npz", "cases": len(oct_ids),
            "shape": list(oct_array.shape),
            "class_names": list(NativeOCTSemanticMapper.CLASS_NAMES),
            "vessel_rule": "label_3 AND NOT cleaned_instrument",
            "instrument_rule": "NOT label_2 AND scenario tool-component union",
            "ilm_rule": "connected component of (label_2 AND NOT label_1) with maximum overlap with GT-homography-projected CF ILM",
            "scenario_to_tool": NativeOCTSemanticMapper.DEFAULT_SCENARIO_TO_TOOL,
            "scenario_tool_labels": {
                key: list(value)
                for key, value in NativeOCTSemanticMapper.DEFAULT_SCENARIO_TOOL_LABELS.items()
            },
            "diagnostics": oct_diagnostics,
        },
        "storage": "binary masks packed along width with numpy.packbits(bitorder=little)",
    }
    SemanticMaskCache.write_manifest(output / "manifest.json", manifest)
    print(f"Prepared canonical mask cache under {output.resolve()}", flush=True)
    print(f"CF {cf_array.shape} | OCT {oct_array.shape}", flush=True)


if __name__ == "__main__":
    main()
