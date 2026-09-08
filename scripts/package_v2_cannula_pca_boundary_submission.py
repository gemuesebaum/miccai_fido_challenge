#!/usr/bin/env python3
"""Build a root-correct FIDO Task-2 ZIP for the v2 pipeline's PCA-BOUNDARY
cannula variant (segmentation-only PCA axis + boundary heuristic +
radius-bounded refinement -- see
``fido_pipeline.mask_registration.v2.tool_only.CannulaPCABoundaryToolOnlyStrategy``).

This is a SIBLING of ``package_v2_cannula_submission.py`` (the keypoint-ray
variant), not a replacement -- both scripts, and both packaged inference
adapters (``submission/inference_v2.py`` vs.
``submission/inference_v2_pca_boundary.py``), remain independently usable.

Unlike the keypoint-ray variant, this one needs NO cannula keypoint-model
checkpoints at all (no tip-detection model anywhere in the pipeline) -- only
the 12 ``production_ensemble_01`` segmentation checkpoint directories (4
groups x 3 splits), making this archive smaller.

Usage:
    python scripts/package_v2_cannula_pca_boundary_submission.py \\
        --output outputs/submission/v2_cannula_pca_boundary.zip
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch

PRODUCTION_RUN_ID = "production_ensemble_01"
GROUPS = ("cf_vessel_ilm_convnext", "cf_tools_no_ilm_convnext", "oct_vessel_ilm_convnext", "oct_tools_no_ilm_convnext")
SPLITS = (0, 1, 2)
ROMA_WEIGHT = "romav2.0.1.pt"
DINO_CACHE = "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa"


def _checkpoint_dirs(train_root: Path) -> list[Path]:
    dirs = [train_root / f"{PRODUCTION_RUN_ID}__{group}__split{split}" for group in GROUPS for split in SPLITS]
    missing = [d for d in dirs if not d.is_dir()]
    if missing:
        raise FileNotFoundError(f"missing checkpoint directories: {missing}")
    return dirs


def package(*, project_root: Path, train_root: Path, torch_hub: Path, destination: Path) -> Path:
    project_root = project_root.resolve()
    train_root = train_root.resolve()
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    dirs = _checkpoint_dirs(train_root)
    weight = torch_hub / "checkpoints" / ROMA_WEIGHT
    dino = torch_hub / DINO_CACHE
    if not weight.is_file():
        raise FileNotFoundError(f"offline RoMaV2 weight missing: {weight}")
    if not (dino / "hubconf.py").is_file():
        raise FileNotFoundError(f"offline DINOv3 Torch Hub source missing: {dino}")

    with tempfile.TemporaryDirectory(prefix="fido_v2_pca_boundary_package_") as temporary:
        stage = Path(temporary)
        shutil.copy2(project_root / "submission" / "inference_v2_pca_boundary.py", stage / "inference.py")
        shutil.copy2(project_root / "submission" / "requirements.txt", stage / "requirements.txt")
        torch.save({"note": "unused placeholder -- v2's load_model reads training_checkpoints/ instead"}, stage / "model_1.pth")

        shutil.copytree(
            project_root / "src" / "fido_pipeline", stage / "src" / "fido_pipeline",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            project_root / "external" / "romav2", stage / "external" / "romav2",
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "tests", "benchmarks"),
        )

        (stage / "torch_hub" / "checkpoints").mkdir(parents=True, exist_ok=True)
        shutil.copy2(weight, stage / "torch_hub" / "checkpoints" / ROMA_WEIGHT)
        shutil.copytree(
            dino, stage / "torch_hub" / DINO_CACHE,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "notebooks"),
        )

        checkpoints_stage = stage / "training_checkpoints"
        checkpoints_stage.mkdir(parents=True, exist_ok=True)
        for source_dir in dirs:
            shutil.copytree(
                source_dir, checkpoints_stage / source_dir.name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage))

    validate(destination)
    return destination


def validate(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
    required = {
        "inference.py", "requirements.txt", "model_1.pth",
        f"torch_hub/checkpoints/{ROMA_WEIGHT}", f"torch_hub/{DINO_CACHE}/hubconf.py",
    }
    required |= {
        f"training_checkpoints/{PRODUCTION_RUN_ID}__{group}__split{split}/best.pt"
        for group in GROUPS for split in SPLITS
    }
    missing = required - names
    if missing:
        raise RuntimeError(f"v2 pca_boundary submission archive is incomplete: {sorted(missing)}")
    # NOT required (unlike the keypoint-ray variant): this pipeline uses no
    # cannula keypoint-model checkpoints at all.
    forbidden_hint = {name for name in names if "tool_keypoints_02__cf" in name or "mask_tip_keypoints_02" in name}
    if forbidden_hint:
        raise RuntimeError(
            f"v2 pca_boundary archive unexpectedly packaged keypoint-model checkpoints: {sorted(forbidden_hint)[:3]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--train-root", type=Path, default=None, help="default: <project-root>/outputs/training")
    parser.add_argument("--torch-hub", type=Path, default=None, help="default: <project-root>/.cache/torch/hub")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    train_root = args.train_root or (project_root / "outputs" / "training")
    torch_hub = args.torch_hub or (project_root / ".cache" / "torch" / "hub")

    output = package(project_root=project_root, train_root=train_root, torch_hub=torch_hub, destination=args.output)
    print(f"Validated offline v2 pca_boundary submission: {output}")
    print(f"Archive size: {output.stat().st_size / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
