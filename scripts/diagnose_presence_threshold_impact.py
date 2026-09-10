#!/usr/bin/env python3
"""How often does v2's ``PerClassBilateralPresenceProcessor`` (the per-class
bilateral presence threshold) actually zero out a class, on the full FIDO
Task-2 population -- and does that zeroing ever remove the ONLY evidence a
case has for a given tool class (i.e. change what's still active vs. what
the raw segmentation itself found)?

Segmentation-only (no RoMa matching, no registration) -- this only needs the
v2 preprocessing chain (``UnifiedObjectConsistencyProcessor`` ->
``PerClassBilateralPresenceProcessor``) run once per case on the production
ensemble's own fundus/OCT mask providers, so it's cheap relative to a full
registration benchmark.

Usage:
    python scripts/diagnose_presence_threshold_impact.py \\
        --raw data/raw --train-root outputs/training \\
        --output outputs/presence_threshold_diagnostic/<run_id>
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fido_pipeline.deployment import production_pipeline_recipe
from fido_pipeline.mask_registration import MaskPair
from fido_pipeline.mask_registration.v2.preprocessing import (
    PerClassBilateralPresenceProcessor, UnifiedObjectConsistencyProcessor,
)

TOOL_CLASSES = ("forceps", "endoilluminator", "cannula")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--roma-repository", type=Path, default=Path("external/romav2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from benchmark_final_pipeline import ProjectionCacheFidoDataset
    from fido_pipeline.deployment import CompositeMaskProvider, PrecomputedOCTProjectionPreprocessor

    args.output.mkdir(parents=True, exist_ok=True)

    print("Building segmentation-only providers (production_ensemble_01)...", flush=True)
    v1_recipe = production_pipeline_recipe(
        train_root=args.train_root, roma_repository=args.roma_repository, device=args.device,
        name="presence_threshold_diagnostic",
    )
    v1_recipe.postprocessing = "passthrough"  # raw fused probabilities; the v2 chain does its own cleanup below
    fundus_provider, oct_provider = v1_recipe.build_providers()
    specialists = oct_provider.providers if isinstance(oct_provider, CompositeMaskProvider) else (oct_provider,)
    for specialist in specialists:
        specialist.preprocessor = PrecomputedOCTProjectionPreprocessor(flip_horizontal=True)

    object_consistency = UnifiedObjectConsistencyProcessor(keep_largest_component=True)
    presence = PerClassBilateralPresenceProcessor()

    dataset = ProjectionCacheFidoDataset(args.raw, args.projection_cache)
    references = dataset.references
    if args.limit:
        references = references[: args.limit]
    print(f"{len(references)} cases", flush=True)

    zeroed_by_class = Counter()
    raw_present_by_class = Counter()
    records = []
    started_all = perf_counter()
    for index, reference in enumerate(references, 1):
        case = dataset.load(reference)
        fundus = fundus_provider.provide(case.microscope_image)
        oct_prediction = oct_provider.provide(case.oct_volume)
        pair = MaskPair(
            fixed=fundus.mask.astype(np.float32), moving=oct_prediction.mask.astype(np.float32),
            class_names=fundus.class_names, case_id=reference.case_id,
        )
        raw_active = {
            name: bool((pair.fixed[i] >= 0.5).any() or (pair.moving[i] >= 0.5).any())
            for i, name in enumerate(pair.class_names) if name in TOOL_CLASSES
        }
        processed = object_consistency.process(pair)
        final = presence.process(processed)
        bilateral_classes = set(final.metadata["bilateral_classes"])
        zeroed_this_case = []
        for name, was_present in raw_active.items():
            if was_present and name not in bilateral_classes:
                zeroed_by_class[name] += 1
                zeroed_this_case.append(name)
            if was_present:
                raw_present_by_class[name] += 1
        records.append({
            "case_id": reference.case_id, "scenario": reference.scenario,
            "raw_active_tools": [name for name, present in raw_active.items() if present],
            "zeroed_by_presence_threshold": zeroed_this_case,
        })
        if index % 50 == 0 or index == len(references):
            elapsed = perf_counter() - started_all
            print(f"[{index}/{len(references)}] elapsed={elapsed:.0f}s zeroed_so_far={dict(zeroed_by_class)}", flush=True)

    (args.output / "cases.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")

    summary = {
        "case_count": len(references),
        "raw_present_by_class": dict(raw_present_by_class),
        "zeroed_by_presence_threshold_by_class": dict(zeroed_by_class),
        "zeroed_fraction_of_present_by_class": {
            name: (zeroed_by_class[name] / raw_present_by_class[name]) if raw_present_by_class[name] else None
            for name in TOOL_CLASSES
        },
        "cases_with_any_zeroing": sum(1 for r in records if r["zeroed_by_presence_threshold"]),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("\n[SUMMARY]")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
