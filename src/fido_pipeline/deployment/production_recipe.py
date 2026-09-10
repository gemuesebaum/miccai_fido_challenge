"""The current production pipeline -- single source of truth.

"The 30 pipeline" (notebook 30's own recipe-construction cell: the
``production_ensemble_01`` 3-split ensembles across all four segmentation
tasks, ``object_consistency`` postprocessing, no largest-component
filtering) is what actually registers images end to end -- it's what
notebook 30 itself uses, and what several benchmark scripts this session
(``cannula_tool_only_vs_keypoint_benchmark.py``,
``benchmark_final_pipeline_dice_score_sweep.py``) rebuilt ad hoc, byte-for-
byte identically, because there was nowhere shared to import it from.

This module IS that shared place. Change a default here and every caller
picks it up; a v2 pipeline should start by importing ``production_pipeline_recipe``
and diffing against it (e.g. ``dataclasses.replace`` on the returned
``FidoPipelineRecipe``, or overriding one branch's ``.pipeline.recipe.<field>``
-- see ``RegistrationBranch``'s own docstring), not by re-deriving the
construction from scratch a fourth time.
"""

from __future__ import annotations

from pathlib import Path

from .pipeline_recipe import FidoPipelineRecipe, SegmenterEnsembleSpec, SegmenterSpec, default_fido_pipeline_recipe

PRODUCTION_RUN_ID = "production_ensemble_01"
PRODUCTION_CHECKPOINT = "best"
PRODUCTION_THRESHOLD = 0.5
PRODUCTION_SPLIT_COUNT = 3
# Notebook 30's own overrides on top of default_fido_pipeline_recipe's
# defaults -- see that function's own docstring for what's left untouched
# (refine_tool_only="never", follow_up_refiner=None, evidence_analyzer, ...).
PRODUCTION_POSTPROCESSING = "object_consistency"
PRODUCTION_KEEP_LARGEST_COMPONENT = False


def production_ensemble_spec(
    train_root: Path, modality: str, task: str, *,
    run_id: str = PRODUCTION_RUN_ID, checkpoint: str = PRODUCTION_CHECKPOINT,
    threshold: float = PRODUCTION_THRESHOLD, split_count: int = PRODUCTION_SPLIT_COUNT,
) -> SegmenterEnsembleSpec:
    """One (modality, task) slot's probability-mean ensemble across
    ``split_count`` splits -- e.g.
    ``production_ensemble_spec(train_root, "cf", "vessel_ilm")`` for
    ``production_ensemble_01__cf_vessel_ilm_convnext__split{0,1,2}``."""
    train_root = Path(train_root)
    return SegmenterEnsembleSpec(tuple(
        SegmenterSpec(
            run=train_root / f"{run_id}__{modality}_{task}_convnext__split{split}",
            checkpoint=checkpoint, threshold=threshold,
        )
        for split in range(split_count)
    ))


def production_pipeline_recipe(
    *, train_root: Path, roma_repository: Path | str = Path("external/romav2"),
    device: str = "auto", name: str = "production_ensemble_01",
    run_id: str = PRODUCTION_RUN_ID, checkpoint: str = PRODUCTION_CHECKPOINT,
    threshold: float = PRODUCTION_THRESHOLD, split_count: int = PRODUCTION_SPLIT_COUNT,
) -> FidoPipelineRecipe:
    """The exact recipe notebook 30 builds by hand -- ``run_id``'s four
    ``split_count``-split ensembles (cf/oct x vessel_ilm/tools_no_ilm), fed
    into ``default_fido_pipeline_recipe`` with ``object_consistency``
    postprocessing and no largest-component filtering.

    ``train_root``/``roma_repository``/``device`` are the only things every
    caller has legitimate reason to vary (where checkpoints/RoMa live,
    which GPU); ``run_id``/``checkpoint``/``threshold``/``split_count``
    exist for comparing a different checkpoint generation (e.g.
    ``final_ema`` instead of ``best``, or a larger ensemble once more splits
    have finished training) without forking this function. Reassign any
    field on the returned recipe afterwards, then call ``.build_pipeline()``
    again to see exactly that change (same convention as
    ``default_fido_pipeline_recipe`` itself documents).
    """
    def ensemble(modality: str, task: str) -> SegmenterEnsembleSpec:
        return production_ensemble_spec(
            train_root, modality, task, run_id=run_id, checkpoint=checkpoint,
            threshold=threshold, split_count=split_count,
        )

    return default_fido_pipeline_recipe(
        name=name,
        cf_vessel_ilm=ensemble("cf", "vessel_ilm"),
        cf_tools=ensemble("cf", "tools_no_ilm"),
        oct_vessel_ilm=ensemble("oct", "vessel_ilm"),
        oct_tools=ensemble("oct", "tools_no_ilm"),
        roma_repository=roma_repository, device=device,
        postprocessing=PRODUCTION_POSTPROCESSING, keep_largest_component=PRODUCTION_KEEP_LARGEST_COMPONENT,
    )
