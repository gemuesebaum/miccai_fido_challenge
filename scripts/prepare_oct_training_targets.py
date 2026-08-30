#!/usr/bin/env python3
"""Create native OCT-space labels by inverse-warping microscope masks."""

from __future__ import annotations

import argparse
from pathlib import Path

from fido_pipeline.data import FidoDataset
from fido_pipeline.training import (
    OCTTargetGenerator, OCTTargetStore, RawMicroscopeAnnotationReader,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/training/oct_targets"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-horizontal-mirror", action="store_true",
        help="Disable the raw-en-face orientation correction (debugging only).",
    )
    parser.add_argument("--progress-interval", type=int, default=50)
    args = parser.parse_args()
    raw = FidoDataset(args.raw)
    annotations = RawMicroscopeAnnotationReader()
    generator = OCTTargetGenerator(horizontal_mirror=not args.no_horizontal_mirror)
    store, manifest = OCTTargetStore(args.output), []
    eligible = [reference for reference in raw.references if annotations.available(reference)]
    for index, reference in enumerate(eligible, start=1):
        if reference.case_id not in label_ids:
            continue
        case = raw.load(reference)
        if case.ground_truth is None:
            continue
        annotation = annotations.load(reference)
        native_shape = tuple(case.oct_volume.shape[index] for index in case.geometry.enface_axes)
        target = generator.generate(
            case_id=case.case_id,
            microscope_probability=annotation.probability,
            normalized_oct_to_microscope=case.ground_truth,
            native_shape=native_shape,
            class_names=annotation.class_names,
        )
        path = store.save(target, overwrite=args.overwrite)
        manifest.append({
            "case_id": case.case_id, "scenario": case.metadata["scenario"],
            "frame_id": case.metadata["frame_id"], "target": path.name,
            "native_shape": native_shape, "source": "inverse_warped_microscope_probability",
            "horizontal_mirror": not args.no_horizontal_mirror,
            "inverted_source_classes": annotation.inverted_source_classes,
            "annotation_convention_flags": annotation.convention_flags,
        })
        if args.progress_interval > 0 and (index % args.progress_interval == 0 or index == len(eligible)):
            print(f"[targets] {index}/{len(eligible)} last={case.case_id} shape={native_shape}", flush=True)
    store.write_manifest(manifest)
    print(f"Prepared {len(manifest)} targets under {args.output}")


if __name__ == "__main__":
    main()
