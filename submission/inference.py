"""Official FIDO Task-2 submission adapter.

Keep this module deliberately thin: the challenge imports it, calls
``load_model`` once, and then calls ``inference`` for every case.
"""

from __future__ import annotations

import sys
from pathlib import Path


SUBMISSION_ROOT = Path(__file__).resolve().parent
RUNTIME_SOURCE = SUBMISSION_ROOT / "src"
if RUNTIME_SOURCE.is_dir():
    sys.path.insert(0, str(RUNTIME_SOURCE))

from fido_pipeline.deployment import SubmissionPipelineFactory


def load_model(model_path):
    roma_repository = SUBMISSION_ROOT / "external" / "romav2"
    return SubmissionPipelineFactory(
        roma_repository=roma_repository,
        device="auto",
    ).from_path(model_path)


def inference(task_id, oct_volume, opmi_image, model):
    if task_id != 1:
        raise ValueError(f"this archive implements Task 2 only, received task_id={task_id}")
    if oct_volume is None:
        return model.fallback_homography.copy()
    return model.infer(oct_volume, opmi_image)
