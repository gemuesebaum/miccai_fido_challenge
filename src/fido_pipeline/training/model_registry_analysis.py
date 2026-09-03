"""One compact notebook-facing interface for fundus and OCT training runs."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .oct_run_analysis import OCTTrainingRunAnalyzer
from .run_analysis import FundusTrainingRunAnalyzer


class SegmentationModelRegistryAnalyzer:
    """Resolve human-readable model IDs to self-describing training runs."""

    def __init__(self, models: Mapping[str, str | Path], *, modality: str) -> None:
        if modality not in {"fundus", "oct"}:
            raise ValueError("modality must be 'fundus' or 'oct'")
        if not models:
            raise ValueError("models cannot be empty")
        self.modality = modality
        self.models = {str(name): Path(path).expanduser().resolve() for name, path in models.items()}

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(self.models)

    def analyzer(self, model_id: str, checkpoint: str = "best.pt"):
        try:
            run = self.models[model_id]
        except KeyError as error:
            raise KeyError(f"unknown model_id={model_id!r}; available={self.model_ids}") from error
        analyzer_type = FundusTrainingRunAnalyzer if self.modality == "fundus" else OCTTrainingRunAnalyzer
        return analyzer_type(run, checkpoint_name=checkpoint)

    def show_training_overview(
        self, model_id: str, *, checkpoint: str = "best.pt", show: bool = True,
    ) -> dict:
        return self.analyzer(model_id, checkpoint).analyze_metadata(show=show)

    def inspect_masks(
        self, model_id: str, raw_root: str | Path, *, split: str = "test",
        scenario: str | None = None, case_count: int = 3,
        case_ids: Sequence[str] | None = None, random_seed: int = 17,
        device: str = "auto", tta: str = "none", threshold=None,
        object_consistency: bool = True, keep_largest_component: bool = False,
        object_discovery_dilation_px: int = 8,
        input_mode: str = "all", checkpoint: str = "best.pt", show: bool = True,
    ) -> dict:
        analyzer = self.analyzer(model_id, checkpoint)
        if self.modality == "oct":
            tool_indices = tuple(
                index for index, name in enumerate(analyzer.class_names)
                if name in {"forceps", "endoilluminator", "cannula"}
            ) if (object_consistency or keep_largest_component) else ()
            return analyzer.inspect_masks(
                raw_root, split=split, scenario=scenario, case_count=case_count,
                case_ids=case_ids, random_seed=random_seed, device=device, tta=tta,
                threshold=threshold, input_mode=input_mode,
                exclusive_class_indices=tool_indices,
                object_consistency=object_consistency,
                keep_largest_component=keep_largest_component,
                object_discovery_dilation_px=object_discovery_dilation_px, show=show,
            )
        selected = self._select_fundus_cases(
            analyzer, split, scenario, case_count, case_ids, random_seed,
        )
        return analyzer.inspect_masks(
            raw_root, split=split, case_count=len(selected), case_ids=selected,
            random_seed=random_seed, device=device, tta=tta, threshold=threshold,
            object_consistency=object_consistency,
            keep_largest_component=keep_largest_component,
            object_discovery_dilation_px=object_discovery_dilation_px, show=show,
        )

    @staticmethod
    def _select_fundus_cases(analyzer, split, scenario, count, case_ids, seed):
        recorded = (
            tuple(dict.fromkeys(
                case_id
                for name in ("training", "validation", "test")
                for case_id in analyzer.metadata.get(f"{name}_case_ids", ())
            ))
            if split == "all" else tuple(analyzer.metadata.get(f"{split}_case_ids", ()))
        )
        eligible = tuple(
            case_id for case_id in recorded
            if scenario is None or case_id.lower().startswith(scenario.lower() + "_")
        )
        if case_ids is not None:
            unknown = set(case_ids) - set(eligible)
            if unknown:
                raise ValueError(f"case IDs are outside the requested run subset: {sorted(unknown)}")
            return tuple(dict.fromkeys(case_ids))
        if not eligible:
            raise ValueError(f"run contains no {split} cases for scenario={scenario!r}")
        count = min(max(int(count), 1), len(eligible))
        return tuple(np.random.default_rng(seed).choice(eligible, count, replace=False).tolist())
