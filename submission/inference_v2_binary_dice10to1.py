"""Official FIDO Task-2 submission adapter -- v2 pipeline, BINARY
representation + 10:1 vessel-weighted Dice refinement variant.

Validated this session on the full 1214-case population: switching every
RoMa correspondence provider from ``SemanticColorRepresentation`` to
``BinaryUnionRepresentation`` fixes a numerical instability in
``tool_guided_vessel``'s Dice refinement (occasional exploded homographies),
and combining it with a 10:1 vessels:everything-else Dice class weighting
(``{"vessels": 10.0, "ilm": 1.0, "forceps": 1.0, "endoilluminator": 1.0,
"cannula": 1.0}``, replacing v1's own ``{"vessels": 7.32, "forceps": 1.0,
"endoilluminator": 0.5, "cannula": 0.5}``) gave the best full-population
result of every configuration tried: challenge AUC 0.7765 with only 37
failed cases (fewer than v1's own 41), versus 0.7736/40 for v2's original
defaults. Cannula ``tool_only`` cases use the standard keypoint-ray
strategy (tip-detection model + skeleton-ray axis), falling back to plain
RoMa/similarity only if tip detection itself fails -- unchanged from v2's
own default ``cannula_tool_only_method``.

This is a SIBLING of ``inference_v2.py``/``inference_v2_pca_boundary.py``,
not a replacement -- see ``scripts/package_v2_binary_dice10to1_submission.py``.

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
        cannula_tool_only_method="keypoint_ray",
    )
    return build_registration_pipeline_v2(recipe)


def inference(task_id, oct_volume, opmi_image, model):
    if task_id != 1:
        raise ValueError(f"this archive implements Task 2 only, received task_id={task_id}")
    if oct_volume is None:
        return model.fallback_homography.copy()
    return model.predict(oct_volume, opmi_image).homography
