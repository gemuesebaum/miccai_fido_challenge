#!/usr/bin/env python3
"""Precompute ensemble-predicted OCT tool masks for every case.

Analogous to ``data/processed/semantic_masks_v1/oct_masks.npz`` (GT masks),
but from the actual trained segmentation ensemble instead of ground truth --
the training-time input the mask-input tip keypoint models need in order to
be trained on the same (predicted, imperfect) mask distribution they'll see
at deployment, not just GT.

Loads all three ``production_ensemble_01__oct_tools_no_ilm_convnext__split{0,1,2}``
checkpoints directly (same architecture-from-config approach validated in
notebook 36 -- NOT ``OCTSegmentationInferenceEngine``, which hardcodes the
wrong architecture/projection preset for this checkpoint family), averages
their sigmoid probabilities per case, thresholds with the mean of the three
checkpoints' own calibrated per-class thresholds (``thresholds.json``), and
saves via ``SemanticMaskCache`` (same bit-packed format as the GT cache) so
the training script can load either cache interchangeably.

Reads OCT input from the precomputed projection cache
(``oct_projections_mean_std_max``), not raw OCT volumes -- those are pruned
on the remote cluster once that cache exists (see ``ToolKeypointDataset``'s
docstring), so this must never call ``FidoDataset.load()``.

Usage:
    python scripts/precompute_oct_predicted_masks.py \\
        --output data/processed/oct_masks_predicted_v1/oct_masks.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fido_pipeline.training import load_tool_keypoint_records
from fido_pipeline.training.datasets import oct_projection_specs_from_names
from fido_pipeline.training.models import FundusHighResolutionToolExtentConvNeXtUNet
from fido_pipeline.training.semantic_mask_cache import SemanticMaskCache

DEFAULT_SPLITS = (
    "outputs/remote/training/production_ensemble_01__oct_tools_no_ilm_convnext__split0",
    "outputs/remote/training/production_ensemble_01__oct_tools_no_ilm_convnext__split1",
    "outputs/remote/training/production_ensemble_01__oct_tools_no_ilm_convnext__split2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dirs", type=Path, nargs=3, default=[Path(p) for p in DEFAULT_SPLITS])
    parser.add_argument(
        "--keypoints", type=Path, default=Path("data/processed/tool_keypoints_v1/tool_keypoints.jsonl"),
        help="Used only to enumerate case_ids/scenarios -- same case list every keypoint model already uses.",
    )
    parser.add_argument(
        "--projection-cache", type=Path, default=Path("data/processed/oct_projections_mean_std_max"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(checkpoint_dir: Path, device: torch.device):
    payload = torch.load(checkpoint_dir / "best.pt", map_location="cpu", weights_only=False)
    config = payload["configuration"]
    class_names = tuple(config["class_names"])
    specs = oct_projection_specs_from_names(config["input_channel_names"])
    model = FundusHighResolutionToolExtentConvNeXtUNet(
        len(class_names), tool_indices=tuple(range(len(class_names))), pretrained=False,
    ).eval().to(device)
    model.load_state_dict(payload["model"], strict=True)
    thresholds_path = checkpoint_dir / "thresholds.json"
    thresholds = json.loads(thresholds_path.read_text())["threshold_by_class"] if thresholds_path.is_file() else {
        name: 0.5 for name in class_names
    }
    return model, class_names, specs, thresholds


def load_projection(projection_cache: Path, scenario: str, frame_id: str, specs) -> np.ndarray:
    channel_names = tuple(spec.name for spec in specs)
    with np.load(projection_cache / scenario / f"{frame_id}.npz", allow_pickle=False) as archive:
        names = tuple(archive["projection_names"].tolist())
        stored = archive["projections"]
        channels = np.stack([stored[names.index(name)] for name in channel_names])
    return channels.astype(np.float32)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    records = load_tool_keypoint_records(args.keypoints)
    case_ids = sorted(records)
    print(f"{len(case_ids)} cases")

    splits = [load_split(checkpoint_dir, device) for checkpoint_dir in args.checkpoint_dirs]
    class_names = splits[0][1]
    if any(names != class_names for _, names, _, _ in splits):
        raise ValueError("all three splits must share the same class_names order")
    mean_thresholds = {
        name: float(np.mean([thresholds[name] for _, _, _, thresholds in splits])) for name in class_names
    }
    print(f"class_names={class_names} | ensemble (mean) thresholds={mean_thresholds}")

    output_masks = []
    scenarios = []
    with torch.inference_mode():
        for index, case_id in enumerate(case_ids):
            scenario, frame_id = case_id.rsplit("_", 1)
            probabilities = []
            for model, _, specs, _ in splits:
                projection = load_projection(args.projection_cache, scenario, frame_id, specs)
                source = torch.from_numpy(projection)[None].to(device)
                probability = torch.sigmoid(model(source))[0].float().cpu().numpy()
                probabilities.append(probability)
            mean_probability = np.mean(probabilities, axis=0)
            thresholded = np.stack([
                mean_probability[class_index] >= mean_thresholds[name]
                for class_index, name in enumerate(class_names)
            ])
            output_masks.append(thresholded)
            scenarios.append(scenario)
            if (index + 1) % 100 == 0 or index == len(case_ids) - 1:
                print(f"  {index + 1}/{len(case_ids)}", flush=True)

    masks_array = np.stack(output_masks)
    SemanticMaskCache.save(
        args.output, case_ids=case_ids, scenarios=scenarios, class_names=class_names, masks=masks_array,
    )
    manifest = {
        "source": "production_ensemble_01__oct_tools_no_ilm_convnext (3-split mean)",
        "checkpoint_dirs": [str(path) for path in args.checkpoint_dirs],
        "class_names": list(class_names),
        "ensemble_mean_thresholds": mean_thresholds,
        "case_count": len(case_ids),
    }
    SemanticMaskCache.write_manifest(args.output.with_suffix(".manifest.json"), manifest)
    print(f"wrote {args.output} ({masks_array.shape})")


if __name__ == "__main__":
    main()
