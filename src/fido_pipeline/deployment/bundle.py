"""Create the portable model bundle consumed by the submission factory."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch


# Maps each training script's own model-variant key (recorded in run.json) to
# the corresponding SubmissionPipelineFactory.ARCHITECTURES key. Letting the
# bundle infer this from the run itself (rather than requiring a caller to
# retype it) is what makes architecture selection follow directly from a
# run directory's own name/metadata.
FUNDUS_VARIANT_TO_ARCHITECTURE = {
    "standard": "fundus_standard",
    "high_resolution": "fundus_high_resolution",
    "high_resolution_tool_union": "fundus_high_resolution_tool_union",
    "high_resolution_tool_extent": "fundus_high_resolution_tool_extent",
    "fsg_net": "fundus_fsg_net",
    "nnunet_v2_faithful": "fundus_nnunet_v2",
    "nnunet_modern": "fundus_nnunet_v2",
    "nnunet_modern_vessel_rest": "fundus_nnunet_v2_vessel_rest",
    "nnunet_modern_class_refine": "fundus_nnunet_v2_class_refine",
    "nnunet_v2_tool_extent": "fundus_nnunet_v2_tool_extent",
}
OCT_VARIANT_TO_ARCHITECTURE = {
    "standard": "oct_legacy_square",
    "high_resolution": "oct_high_resolution",
    "high_resolution_tool_union": "oct_high_resolution_tool_union",
    "high_resolution_tool_extent": "oct_high_resolution_tool_extent",
    "fsg_net": "oct_fsg_net",
    "nnunet_v2": "oct_nnunet_v2",
    "nnunet_v2_tool_extent": "oct_nnunet_v2_tool_extent",
}
CHECKPOINT_FILENAMES = {"best": "best.pt", "ema": "final_ema.pt"}


def resolve_checkpoint(run: str | Path, checkpoint: str = "best") -> Path:
    """Resolve one run directory (or an explicit file) to a checkpoint path.

    ``checkpoint`` is ``"best"`` or ``"ema"`` (-> best.pt / final_ema.pt), or
    ``"auto"`` to reproduce the historical best/final/latest fallback order.
    A bare file path is returned unchanged.
    """
    path = Path(run)
    if path.is_file():
        return path
    if checkpoint == "auto":
        for name in ("best.pt", "final.pt", "latest.pt"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"no best.pt, final.pt, or latest.pt below {path}")
    try:
        filename = CHECKPOINT_FILENAMES[checkpoint]
    except KeyError as error:
        raise ValueError(f"checkpoint must be one of {tuple(CHECKPOINT_FILENAMES)} or 'auto'") from error
    candidate = path / filename
    if not candidate.is_file():
        raise FileNotFoundError(f"{filename} not found below {path}")
    return candidate


class SubmissionBundleBuilder:
    def __init__(self, *, configuration: dict | None = None) -> None:
        self.configuration = dict(configuration or {})
        self._fundus: list[dict] = []
        self._oct: list[dict] = []

    def add_fundus(self, checkpoint, *, architecture: str | None = None, threshold=None):
        self._fundus.append(
            self._model_spec(checkpoint, architecture, modality="fundus", threshold=threshold)
        )
        return self

    def add_oct(self, checkpoint, *, architecture: str | None = None, threshold=None):
        self._oct.append(
            self._model_spec(checkpoint, architecture, modality="oct", threshold=threshold)
        )
        return self

    def build(self) -> dict:
        if not self._fundus or not self._oct:
            raise ValueError("at least one model is required for each modality")
        return {
            "schema_version": 1,
            "configuration": dict(self.configuration),
            "fundus_models": list(self._fundus),
            "oct_models": list(self._oct),
        }

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.build(), destination)
        return destination

    @staticmethod
    def _model_spec(checkpoint, architecture, *, modality: str, threshold=None):
        checkpoint = Path(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        configuration = payload.get("configuration", {})
        class_names = tuple(configuration.get("class_names", ()))
        if not class_names:
            raise ValueError(f"checkpoint has no configured class names: {checkpoint}")
        thresholds = payload.get("class_thresholds", {})
        thresholds_path = checkpoint.parent / "thresholds.json"
        if not thresholds and thresholds_path.is_file():
            thresholds = json.loads(thresholds_path.read_text()).get(
                "threshold_by_class", {}
            )
        # None (default) = the checkpoint's own tuned/calibrated thresholds
        # above, untouched. A float overrides every class uniformly; a
        # {class_name: threshold} mapping overrides individually.
        if threshold is not None:
            thresholds = (
                {**thresholds, **{name: float(value) for name, value in threshold.items()}}
                if isinstance(threshold, Mapping)
                else {name: float(threshold) for name in class_names}
            )
        run_metadata = {}
        run_json_path = checkpoint.parent / "run.json"
        if run_json_path.is_file():
            try:
                run_metadata = json.loads(run_json_path.read_text())
            except (json.JSONDecodeError, OSError):
                run_metadata = {}
        if architecture is None:
            variant_key = "model_variant" if modality == "fundus" else "enface_model_variant"
            # NOT payload.get("model_variant"): that field on the checkpoint
            # itself means "which snapshot" ("standard" vs "ema", set by
            # Trainer._checkpoint), a different thing entirely from run.json's
            # architecture-choice variant -- falling back to it silently
            # picked the wrong architecture for "standard"/best.pt (coincides
            # with a real table key) and loudly failed for "ema"/final_ema.pt.
            variant = run_metadata.get(variant_key, "standard")
            table = FUNDUS_VARIANT_TO_ARCHITECTURE if modality == "fundus" else OCT_VARIANT_TO_ARCHITECTURE
            try:
                architecture = table[variant]
            except KeyError as error:
                raise ValueError(
                    f"cannot auto-infer architecture for {modality} variant {variant!r} "
                    f"(run.json: {run_json_path}); pass architecture= explicitly. "
                    f"Known variants: {tuple(table)}"
                ) from error
        loss_profile = run_metadata.get("loss_profile")
        return {
            "architecture": architecture,
            "state_dict": payload["model"],
            "class_names": class_names,
            "class_thresholds": thresholds,
            "checkpoint_epoch": payload.get("epoch"),
            "checkpoint_variant": payload.get("model_variant", "standard"),
            "roi_size": configuration.get("sliding_window_roi_size"),
            "overlap": configuration.get("sliding_window_overlap", .5),
            "window_batch_size": configuration.get("sliding_window_batch_size", 4),
            "input_channel_names": configuration.get("input_channel_names"),
            "input_shape": configuration.get("input_shape"),
            # Resolution/tip-robustness screen additions (see
            # ExclusiveClassSegmentationLoss/*ConvNeXtUNet) -- default to
            # exactly the historical behavior when the run predates them.
            "backbone": run_metadata.get("backbone", "tiny"),
            "global_context": run_metadata.get("global_context", False),
            "stem": run_metadata.get("stem", "patchify"),
            "activation": (
                "background_reference_softmax" if loss_profile == "background_softmax" else "sigmoid"
            ),
            "run_name": checkpoint.parent.name,
            "checkpoint_name": checkpoint.name,
        }
