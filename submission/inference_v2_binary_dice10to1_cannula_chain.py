"""Official FIDO Task-2 submission adapter -- v2 pipeline, BINARY
representation + 10:1 vessel-weighted Dice refinement (same as
``inference_v2_binary_dice10to1.py``), PLUS a three-level cannula
``tool_only`` fallback chain instead of the usual two-level one:

    keypoint-ray tip detection
      -> (on failure) PCA-boundary (notebook 44's segmentation-only
         PCA-axis + boundary-heuristic method -- no tip-detection model,
         fails only on a degenerate/empty mask, which is rare)
      -> (on failure) plain RoMa/similarity fit

Every other setting is identical to ``inference_v2_binary_dice10to1.py``;
this is a SIBLING submission, not a replacement, to compare the two-level
and three-level cannula fallback chains head to head.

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

DICE_CLASS_WEIGHTS_10TO1 = {"vessels": 10.0, "ilm": 1.0, "forceps": 1.0, "endoilluminator": 1.0, "cannula": 1.0}


def load_model(model_path):
    del model_path  # ignored -- v2 loads from the packaged training_checkpoints/ directory instead
    recipe = PipelineRecipeV2(
        train_root=SUBMISSION_ROOT / "training_checkpoints",
        roma_repository=SUBMISSION_ROOT / "external" / "romav2",
        device="auto",
        roma_representation="binary",
        dice_class_weights=DICE_CLASS_WEIGHTS_10TO1,
        cannula_tool_only_method="keypoint_ray_then_pca_boundary",
    )
    return build_registration_pipeline_v2(recipe)


def inference(task_id, oct_volume, opmi_image, model):
    if task_id != 1:
        raise ValueError(f"this archive implements Task 2 only, received task_id={task_id}")
    if oct_volume is None:
        return model.fallback_homography.copy()
    return model.predict(oct_volume, opmi_image).homography
