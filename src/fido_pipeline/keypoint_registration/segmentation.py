"""Ensemble tool segmentation, isolated from RoMa/registration.

Deliberately does NOT go through ``default_fido_pipeline_recipe``/
``FidoPipelineRecipe``: building any ``FidoPipelineRecipe`` unconditionally
constructs all 10 registration branches too (loading the RoMa v2 matcher)
-- a real cost with nothing to do with segmentation.
``SubmissionBundleBuilder`` + ``SubmissionPipelineFactory`` are the two
classes ``FidoPipelineRecipe.build_providers()`` itself calls internally --
used directly here for the exact same real ensemble segmentation models
with none of that side effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fido_pipeline.deployment import MaskPrediction, SubmissionBundleBuilder, SubmissionPipelineFactory
from fido_pipeline.deployment.bundle import resolve_checkpoint

from .baseclass import ToolSegmenter


@dataclass(slots=True)
class EnsembleToolSegmenter(ToolSegmenter):
    """One modality's ``tools_no_ilm`` 3-split ensemble -- built once via
    ``.build(...)``, reused across every case a pipeline runs.

    ``flip_horizontal`` records whether this modality's own deployed
    preprocessor mirrors its input before the model sees it (True for OCT,
    ``OCTProjectionPreprocessor``'s default; False for CF, which has no
    such step) -- so ``tool_mask(..., native_orientation=True)`` knows
    whether to undo it.
    """

    modality: str                     # 'cf' or 'oct'
    provider: object                  # fido_pipeline.deployment.baseclass.MaskProvider (a SemanticMaskProvider here)
    flip_horizontal: bool

    def segment(self, source: np.ndarray) -> MaskPrediction:
        return self.provider.provide(source)

    def tool_mask(self, prediction: MaskPrediction, tool_name: str, *, native_orientation: bool = True) -> np.ndarray:
        mask = prediction.mask[prediction.class_names.index(tool_name)]
        return np.fliplr(mask) if (native_orientation and self.flip_horizontal) else mask

    def tool_probability(self, prediction: MaskPrediction, tool_name: str, *, native_orientation: bool = True) -> np.ndarray:
        probability = prediction.probability[prediction.class_names.index(tool_name)]
        return np.fliplr(probability) if (native_orientation and self.flip_horizontal) else probability


def build_ensemble_segmenters(
    *, train_root: Path, run_id: str = "production_ensemble_01", task: str = "tools_no_ilm",
    checkpoint: str = "best", threshold: float = 0.5,
    cf_output_shape: tuple[int, int] | None = None, oct_output_shape: tuple[int, int] | None = None,
    output_class_names: tuple[str, ...] = ("forceps", "endoilluminator", "cannula"),
    roma_repository: Path | str = Path("external/romav2"), device: str = "auto",
) -> tuple[EnsembleToolSegmenter, EnsembleToolSegmenter]:
    """Build BOTH modalities' segmenters from one bundle.

    ``SubmissionBundleBuilder.build()`` requires at least one model for
    EACH modality (``fundus_models``/``oct_models`` both non-empty) --
    despite ``EnsembleToolSegmenter`` itself being a single-modality
    object, the two can't be built from independent per-modality builders,
    each populating only its own side; this builds one bundle with both,
    then splits the two resulting providers apart.
    """
    builder = SubmissionBundleBuilder(configuration={
        "postprocessing": "object_consistency",
        "keep_largest_component": False,
        "tool_union_threshold": 0.5,
        "output_class_names": output_class_names,
        "oct_class_mapping": {name: name for name in output_class_names},
    })
    for split in range(3):
        builder.add_fundus(
            resolve_checkpoint(train_root / f"{run_id}__cf_{task}_convnext__split{split}", checkpoint),
            threshold=threshold,
        )
        builder.add_oct(
            resolve_checkpoint(train_root / f"{run_id}__oct_{task}_convnext__split{split}", checkpoint),
            threshold=threshold,
        )
    # roma_repository is a required constructor argument but never touched by
    # providers_from_bundle() -- SubmissionPipelineFactory only stores it.
    factory = SubmissionPipelineFactory(roma_repository=Path(roma_repository), device=device)
    fundus_provider, oct_provider = factory.providers_from_bundle(builder.build())
    if cf_output_shape is not None:
        fundus_provider.output_shape = cf_output_shape
    if oct_output_shape is not None:
        oct_provider.output_shape = oct_output_shape
    cf_segmenter = EnsembleToolSegmenter(modality="cf", provider=fundus_provider, flip_horizontal=False)
    oct_segmenter = EnsembleToolSegmenter(modality="oct", provider=oct_provider, flip_horizontal=True)
    return cf_segmenter, oct_segmenter
