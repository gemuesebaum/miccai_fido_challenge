#!/usr/bin/env python3
"""Extract tool tip/junction keypoint labels for CF and OCT.

Only forceps and cannula -- endoilluminator is excluded entirely (not a
tool of interest for registration; per-scenario checks also showed its tip
essentially never lands within the OCT crop, see git history). Only real
ground-truth annotations are extracted -- no heuristic derivation for
anything:

- ``tip`` -- 1 point (cannula) or 2 points (forceps: left + right head,
  class-agnostic -- no left/right identity is kept downstream). Exact
  simulator ground truth for both tools.
- ``junction`` -- forceps only (exact ground truth, ``Joint Tip``). Cannula
  has no raw junction annotation, and no heuristic replacement either: an
  earlier thin-to-thick "skeleton knee" derivation was tried and dropped --
  the thickness profile along a real cannula turned out to be a smooth,
  continuous taper the entire length in every case checked, not a genuine
  two-segment thin/thick shape, so the "knee" it found was just an
  arbitrary point on that taper, not a real anatomical feature. Cannula
  frames simply have no junction (presence label False), same as
  endoilluminator would have had.

CF labels come straight from the raw ``Numerical/<frame>.json`` keypoints
(exact simulator ground truth, no derivation). OCT labels are the CF
keypoints projected through the same per-frame ground-truth homography
already used elsewhere in this project. A frame passing the (bilateral,
whole-mask) visibility check does NOT guarantee any specific projected
point lands on the mask -- e.g. the joint can be clearly visible in CF
while only one forceps prong (or nothing at the joint's location at all)
is actually inside the narrow OCT crop. OCT tips are always projected and
kept, snapped onto the mask if the ground-truth homography's imperfect
CF/OCT registration lands them just outside it; the OCT junction instead
gets a strict, binary mask-membership check and is dropped (not snapped)
when it doesn't land on the mask at all -- landing off-mask there usually
means the joint genuinely isn't in view, not just a registration nudge.

Entry/"Start" is deliberately NOT a saved label -- it was investigated
(see git history of the now-removed notebooks/29) and dropped: given the
tool mask (already available from the existing tools_no_ilm segmentation
model) and a predicted tip, the far end of the tool is just the mask's own
opposite skeleton endpoint, cheaply computed at inference time with no
learned channel needed.

Usage:
    python scripts/extract_tool_keypoints.py \\
        --raw data/raw --masks-root data/processed/semantic_masks_v1 \\
        --output data/processed/tool_keypoints_v1
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from fido_pipeline.training import SemanticMaskCache

TOOL_CLASSES = ("forceps", "cannula")
TOOL_KEYPOINT_ALIASES = {
    "forceps": ("Forceps", "Endgripping Forceps"),
    "cannula": ("Cannula SRI", "Cannula"),
}
DILATION_RADIUS_PX = 8


def parse_case_id(case_id: str) -> tuple[str, str]:
    scenario, frame_id = case_id.rsplit("_", 1)
    return scenario, frame_id


def load_numerical(raw_root: Path, scenario: str, frame_id: str) -> dict:
    path = raw_root / "Task 2" / scenario / "Numerical" / f"{frame_id}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_keypoints(numerical: dict, tool_class: str) -> dict | None:
    keypoints = numerical.get("Keypoints", {})
    for alias in TOOL_KEYPOINT_ALIASES[tool_class]:
        if alias in keypoints:
            return keypoints[alias]
    return None


def project_point(homography: np.ndarray, point_xy) -> np.ndarray:
    vector = homography @ np.array([point_xy[0], point_xy[1], 1.0])
    return vector[:2] / vector[2]


def cf_to_oct_homography(ground_truth: np.ndarray, oct_shape: tuple[int, int]) -> np.ndarray:
    """CF/microscope pixel -> raw-scan OCT pixel (the orientation
    ``oct_projections_mean_std_max``/``ProjectionGenerator`` actually use).

    The FIDO ground truth's own ``pixel_to_normalized`` convention
    (``x_norm = 1 - 2x/W``) is already mirrored relative to raw OCT scan
    pixels -- ``OCTTargetGenerator`` (see training/targets.py) documents
    this and applies an explicit second horizontal mirror when warping
    masks into the native en-face grid. This function previously omitted
    that same correction, so projected OCT points landed exactly
    mirrored relative to the tool visible in the projection cache.
    """
    height, width = oct_shape
    pixel_to_normalized = np.array([[-2.0 / width, 0, 1], [0, 2.0 / height, -1], [0, 0, 1]])
    native_to_microscope = ground_truth @ pixel_to_normalized
    native_to_microscope = native_to_microscope / native_to_microscope[2, 2]
    mirrored_to_unmirrored = np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    raw_scan_to_microscope = native_to_microscope @ mirrored_to_unmirrored
    return np.linalg.inv(raw_scan_to_microscope)


def largest_component(mask: np.ndarray, dilation_radius_px: int = DILATION_RADIUS_PX) -> np.ndarray:
    """Keep the largest connected component, discovering connectivity on a
    dilated copy first then restricting back to the original pixels
    (reconnects a thin-neck-fragmented object without enlarging the
    returned mask's geometry)."""
    mask = np.asarray(mask, dtype=np.uint8)
    if not mask.any():
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_radius_px + 1,) * 2)
    discovery = cv2.dilate(mask, kernel, iterations=1)
    count, labels = cv2.connectedComponents(discovery, connectivity=8)
    if count <= 2:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (labels == np.argmax(sizes)) & mask.astype(bool)


def point_inside_mask(mask: np.ndarray, point_xy) -> bool:
    x, y = point_xy
    height, width = mask.shape
    xi, yi = int(round(x)), int(round(y))
    return 0 <= xi < width and 0 <= yi < height and bool(mask[yi, xi])


def snap_to_mask(mask: np.ndarray, point_xy):
    """If already on the mask, return unchanged. Otherwise return the
    nearest mask pixel.

    The ground-truth homography doesn't register CF and OCT perfectly, so a
    projected tip can land just outside the (independently, per-pixel
    annotated) tool mask by a few pixels -- purely a registration-precision
    artifact, not evidence the tip isn't there. Snapping onto the mask uses
    that independent annotation to correct it, rather than training the
    heatmap target on a point that's known to be slightly off the visible
    tool. Caller guarantees the mask is non-empty.
    """
    if point_inside_mask(mask, point_xy):
        return point_xy
    ys, xs = np.nonzero(mask)
    x, y = point_xy
    nearest = np.argmin(np.hypot(xs - x, ys - y))
    return (float(xs[nearest]), float(ys[nearest]))


def extract_tool(
    *, fixed_mask, moving_mask, ground_truth, numerical, tool_class, minimum_foreground_pixels,
):
    """Returns a dict with optional 'cf'/'oct' sub-dicts, or None if the
    tool has no usable keypoints/mask at all in this frame. `ground_truth`
    may be None (FidoDataset notes OCT can be absent in ablation cases);
    the 'oct' sub-dict is simply omitted in that case.

    OCT tips are always projected and kept, but SNAPPED onto the mask when
    the (imperfect) ground-truth homography places them just outside it --
    see ``snap_to_mask``. The junction gets a stricter, binary
    mask-membership check instead of snapping: a tool being bilaterally
    "present" (enough mask pixels in both modalities) does NOT mean the
    joint specifically is visible in the narrow OCT crop -- it can be
    clearly visible in CF while only a prong is actually in view in OCT, in
    which case the projected "junction" point is really landing on some
    other nearby structure (a vessel, the other prong) and must be dropped
    rather than snapped to it.
    """
    keypoints_entry = resolve_keypoints(numerical, tool_class)
    if keypoints_entry is None:
        return None

    if tool_class == "forceps":
        if "Left Head Tip" not in keypoints_entry or "Right Head Tip" not in keypoints_entry:
            return None
        cf_tips = [tuple(keypoints_entry["Left Head Tip"]), tuple(keypoints_entry["Right Head Tip"])]
        cf_junction = tuple(keypoints_entry["Joint Tip"]) if "Joint Tip" in keypoints_entry else None
    else:
        if "Tip" not in keypoints_entry:
            return None
        cf_tips = [tuple(keypoints_entry["Tip"])]
        cf_junction = None  # cannula has no junction annotation or heuristic replacement -- see module docstring

    result: dict = {}

    if fixed_mask.sum() >= minimum_foreground_pixels:
        result["cf"] = {"tip": cf_tips, "junction": cf_junction}

    oct_present = ground_truth is not None and moving_mask.sum() >= minimum_foreground_pixels
    if oct_present:
        oct_shape = moving_mask.shape
        cf_to_oct = cf_to_oct_homography(ground_truth, oct_shape)

        oct_tips = [
            snap_to_mask(moving_mask, tuple(project_point(cf_to_oct, p).tolist()))
            for p in cf_tips
        ]

        oct_junction = None
        if cf_junction is not None:
            projected_junction = tuple(project_point(cf_to_oct, cf_junction).tolist())
            if point_inside_mask(moving_mask, projected_junction):
                oct_junction = projected_junction

        result["oct"] = {"tip": oct_tips, "junction": oct_junction}

    return result or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--masks-root", type=Path, default=Path("data/processed/semantic_masks_v1"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/tool_keypoints_v1"))
    parser.add_argument("--minimum-foreground-pixels", type=int, default=25)
    parser.add_argument("--progress-interval", type=int, default=100)
    args = parser.parse_args()

    fundus_cache = SemanticMaskCache.load(args.masks_root / "fundus_masks.npz")
    oct_cache = SemanticMaskCache.load(args.masks_root / "oct_masks.npz")
    fundus_index = {case_id: i for i, case_id in enumerate(fundus_cache.case_ids)}
    oct_index = {case_id: i for i, case_id in enumerate(oct_cache.case_ids)}
    if set(fundus_index) != set(oct_index):
        raise ValueError("fundus/oct semantic mask caches cover different case sets")
    case_ids = sorted(fundus_index)

    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / "tool_keypoints.jsonl"
    coverage = {tool: {"cf": 0, "oct": 0, "cf_junction": 0, "oct_junction": 0} for tool in TOOL_CLASSES}
    written = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for progress_index, case_id in enumerate(case_ids, start=1):
            scenario, frame_id = parse_case_id(case_id)
            numerical = load_numerical(args.raw, scenario, frame_id)
            ground_truth_raw = numerical.get("Ground Truth", {}).get("Task 2")
            ground_truth = np.asarray(ground_truth_raw, dtype=np.float64) if ground_truth_raw is not None else None

            record = {"case_id": case_id, "scenario": scenario, "tools": {}}
            for tool_class in TOOL_CLASSES:
                fixed_mask = largest_component(
                    fundus_cache.masks[fundus_index[case_id], fundus_cache.class_names.index(tool_class)]
                )
                # semantic_masks_v1 is built via OCTTargetGenerator(horizontal_mirror=True)
                # (see training/targets.py), which already lands in the same
                # raw-scan OCT pixel convention as cf_to_oct_homography below --
                # no extra flip needed here. (An earlier version of this script
                # applied a compensating np.fliplr() here, which happened to
                # cancel out against cf_to_oct_homography's own missing mirror --
                # now that that homography is fixed, this must NOT flip too, or
                # the two wrongs would go back to canceling out.)
                moving_mask = largest_component(
                    oct_cache.masks[oct_index[case_id], oct_cache.class_names.index(tool_class)]
                )
                tool_result = extract_tool(
                    fixed_mask=fixed_mask, moving_mask=moving_mask, ground_truth=ground_truth,
                    numerical=numerical, tool_class=tool_class,
                    minimum_foreground_pixels=args.minimum_foreground_pixels,
                )
                if tool_result is not None:
                    record["tools"][tool_class] = tool_result
                    if "cf" in tool_result:
                        coverage[tool_class]["cf"] += 1
                        coverage[tool_class]["cf_junction"] += tool_result["cf"]["junction"] is not None
                    if "oct" in tool_result:
                        coverage[tool_class]["oct"] += 1
                        coverage[tool_class]["oct_junction"] += tool_result["oct"]["junction"] is not None

            if record["tools"]:
                handle.write(json.dumps(record) + "\n")
                written += 1

            if progress_index % args.progress_interval == 0 or progress_index == len(case_ids):
                print(f"[{progress_index}/{len(case_ids)}] {case_id}", flush=True)

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args.raw),
        "masks_root": str(args.masks_root),
        "minimum_foreground_pixels": args.minimum_foreground_pixels,
        "cases_total": len(case_ids),
        "cases_written": written,
        "coverage": coverage,
        "note": (
            "cannula has no junction (no ground truth, no heuristic -- a real "
            "cannula's thickness profile is a smooth taper, not a genuine "
            "thin/thick transition, see module docstring). entry/'Start' is "
            "not a saved label at all -- derive the tool's far end at "
            "inference time from the segmentation mask's own skeleton "
            "(opposite endpoint from the predicted tip)."
        ),
    }
    SemanticMaskCache.write_manifest(args.output / "manifest.json", manifest)
    print(f"Wrote {written}/{len(case_ids)} cases to {output_path}")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
