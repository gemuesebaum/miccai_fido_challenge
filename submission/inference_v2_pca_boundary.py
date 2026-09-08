"""Official FIDO Task-2 submission adapter -- v2 pipeline, PCA-BOUNDARY
cannula variant (segmentation-only PCA axis + boundary heuristic + a
radius-bounded refinement instead of the keypoint-ray tip-detection model;
see ``fido_pipeline.mask_registration.v2.tool_only.CannulaPCABoundaryToolOnlyStrategy``
and ``fido_pipeline.keypoint_registration.pca_boundary``).

This is a SIBLING of ``inference_v2.py`` (the keypoint-ray variant), not a
replacement -- both remain independently buildable/packageable
(``scripts/package_v2_cannula_submission.py`` vs.
``scripts/package_v2_cannula_pca_boundary_submission.py``) so either can be
tested/submitted without losing the other. The only difference from
``inference_v2.py`` is ``cannula_tool_only_method="pca_boundary"`` below and
that this variant needs NO cannula keypoint-model checkpoints at all (no
``training_checkpoints/tool_keypoints_02__cf`` /
``mask_tip_keypoints_02__oct_tips_junction``).

Keep this module deliberately thin: the challenge imports it, calls
``load_model`` once, and then calls ``inference`` for every case.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


SUBMISSION_ROOT = Path(__file__).resolve().parent
RUNTIME_SOURCE = SUBMISSION_ROOT / "src"
if RUNTIME_SOURCE.is_dir():
    sys.path.insert(0, str(RUNTIME_SOURCE))


def _prepare_writable_torch_hub() -> Path:
    """Expose packaged, read-only assets through PyTorch's writable cache layout."""
    packaged = SUBMISSION_ROOT / "torch_hub"
    torch_home = Path("/tmp/fido_submission_torch")
    hub = torch_home / "hub"
    checkpoints = hub / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    assets = (
        (
            packaged / "checkpoints" / "romav2.0.1.pt",
            checkpoints / "romav2.0.1.pt",
        ),
        (
            packaged / "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa",
            hub / "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa",
        ),
    )
    for source, destination in assets:
        if not source.exists():
            raise FileNotFoundError(f"packaged inference asset is missing: {source}")
        if destination.is_symlink() and destination.resolve() != source.resolve():
            destination.unlink()
        if not destination.exists():
            destination.symlink_to(source, target_is_directory=source.is_dir())
    os.environ["TORCH_HOME"] = str(torch_home)
    return torch_home


_prepare_writable_torch_hub()

from fido_pipeline.mask_registration.v2.recipe import PipelineRecipeV2, build_registration_pipeline_v2


def load_model(model_path):
    del model_path  # ignored -- v2 loads from the packaged training_checkpoints/ directory instead
    recipe = PipelineRecipeV2(
        train_root=SUBMISSION_ROOT / "training_checkpoints",
        roma_repository=SUBMISSION_ROOT / "external" / "romav2",
        device="auto",
        cannula_tool_only_method="pca_boundary",
    )
    return build_registration_pipeline_v2(recipe)


def inference(task_id, oct_volume, opmi_image, model):
    if task_id != 1:
        raise ValueError(f"this archive implements Task 2 only, received task_id={task_id}")
    if oct_volume is None:
        return model.fallback_homography.copy()
    return model.predict(oct_volume, opmi_image).homography
