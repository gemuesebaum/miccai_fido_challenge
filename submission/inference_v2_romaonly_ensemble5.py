"""Official FIDO Task-2 submission adapter -- v2 pipeline, 5-split
``production_ensemble_01`` segmentation ensembles, NO cannula-specific
``tool_only`` branch (plain RoMa/similarity handles cannula exactly like
every other tool, same as v1), and NO gradient-based Dice refinement
anywhere: RoMa's own RANSAC-fit homography/similarity transform is used as
the final answer for every branch that calls RoMa at all
(``tool_guided_vessel``/``vessel_primary``/``generic_fallback``/tool_only).

This is a SIBLING of ``inference_v2_romaonly_cannula_chain_ensemble5.py``
with the cannula keypoint-ray/PCA-boundary chain removed -- built specifically
to shrink the archive (no cannula tip-detection keypoint checkpoints needed)
under a tight local disk-space constraint.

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
        ensemble_split_count=5,
        enable_cannula_keypoint_ray=False,
        disable_dice_refinement=True,
    )
    return build_registration_pipeline_v2(recipe)


def inference(task_id, oct_volume, opmi_image, model):
    if task_id != 1:
        raise ValueError(f"this archive implements Task 2 only, received task_id={task_id}")
    if oct_volume is None:
        return model.fallback_homography.copy()
    return model.predict(oct_volume, opmi_image).homography
