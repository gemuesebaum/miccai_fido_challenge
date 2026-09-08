#!/usr/bin/env python3
"""Build a root-correct FIDO Task-2 ZIP for the v2 pipeline (cannula
keypoint-ray registration + v1's reused vessel/tool-guided branches).

Unlike the v1 packager (a single portable ``model_1.pth`` bundle), v2's own
construction path (``PipelineRecipeV2``/``build_registration_pipeline_v2``)
loads each specialist from its own training-run DIRECTORY -- so this script
copies the whole ``production_ensemble_01`` checkpoint set (12 dirs: 4
groups x 3 splits) PLUS the two cannula keypoint checkpoints directly into
the zip under ``training_checkpoints/``, matching the exact directory names
``PipelineRecipeV2``/``cannula`` already expect, rather than repackaging
them through the bundle format at all. ``model_1.pth`` is still written (a
placeholder, unread) purely to satisfy the official harness's own
file-existence check.

Usage:
    python scripts/package_v2_cannula_submission.py --output outputs/submission/v2_cannula.zip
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
CANNULA_CF_RUN_ID = "tool_keypoints_02__cf"
CANNULA_OCT_RUN_ID = "mask_tip_keypoints_02__oct_tips_junction"
ROMA_WEIGHT = "romav2.0.1.pt"
DINO_CACHE = "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa"


def _checkpoint_dirs(train_root: Path) -> list[Path]:
    dirs = [train_root / f"{PRODUCTION_RUN_ID}__{group}__split{split}" for group in GROUPS for split in SPLITS]
    dirs += [train_root / CANNULA_CF_RUN_ID, train_root / CANNULA_OCT_RUN_ID]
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

    with tempfile.TemporaryDirectory(prefix="fido_v2_package_") as temporary:
        stage = Path(temporary)
        shutil.copy2(project_root / "submission" / "inference_v2.py", stage / "inference.py")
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
    required |= {
        f"training_checkpoints/{CANNULA_CF_RUN_ID}/best.pt",
        f"training_checkpoints/{CANNULA_OCT_RUN_ID}/best.pt",
    }
    missing = required - names
    if missing:
        raise RuntimeError(f"v2 submission archive is incomplete: {sorted(missing)}")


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
    print(f"Validated offline v2 submission: {output}")
    print(f"Archive size: {output.stat().st_size / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
