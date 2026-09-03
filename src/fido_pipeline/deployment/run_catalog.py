"""Auto-discover trained run directories and classify them by category.

Classification is name-based, following this project's own RUN_ID/tag
convention (``<run_id>__cf_vessel_ilm_...``, ``<run_id>__oct_tools_...``,
etc.) -- it is a discovery/browsing aid, not a guarantee about actual class
composition. Always check ``class_names`` on the returned ``TrainingRunInfo``
before picking a run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


_MODALITY_PATTERNS = {
    "oct": re.compile(r"(?:^|_)oct(?:_|$)"),
    "cf": re.compile(r"(?:^|_)cf(?:_|$)"),
}


@dataclass(frozen=True, slots=True)
class TrainingRunInfo:
    name: str
    path: Path
    modality: str  # "cf" | "oct"
    task: str  # "vessel_ilm" | "tools"
    class_names: tuple[str, ...]
    checkpoints: tuple[str, ...]
    status: str | None
    test_mean_dice: float | None
    spatial_strategy: str | None  # "full" | "sliding" | None (OCT / not recorded)
    # How FundusTrainingRunAnalyzer/OCTTrainingRunAnalyzer actually run this
    # checkpoint at eval time -- "full_frame" (single whole-image forward
    # pass) or "sliding_window_512" (tiled MONAI inference). Must match how
    # the run was trained (spatial_strategy) or predictions are eval-time
    # artifacts, not model quality -- see run_analysis.py's roi_size choice.
    inference_mode: str


class TrainingRunCatalog:
    """Scan one or more training-output roots and group runs by category."""

    CATEGORIES = ("cf_vessel_ilm", "cf_tools", "oct_vessel_ilm", "oct_tools")

    def __init__(self, roots: Sequence[str | Path]) -> None:
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self._runs = self._scan()

    def _scan(self) -> tuple[TrainingRunInfo, ...]:
        runs, seen = [], set()
        for root in self.roots:
            if not root.is_dir():
                continue
            for path in sorted(root.iterdir()):
                if not path.is_dir() or path.name in seen:
                    continue
                info = self._classify(path)
                if info is not None:
                    seen.add(path.name)
                    runs.append(info)
        return tuple(runs)

    @staticmethod
    def _classify(path: Path) -> TrainingRunInfo | None:
        name = path.name
        modality = next(
            (key for key, pattern in _MODALITY_PATTERNS.items() if pattern.search(name)),
            None,
        )
        if modality is None:
            return None
        lowered = name.lower()
        if "tool" in lowered:
            task = "tools"
        elif "vessel" in lowered or "ilm" in lowered:
            task = "vessel_ilm"
        else:
            return None
        class_names, status, test_mean_dice, spatial_strategy = (), None, None, None
        run_json = path / "run.json"
        if run_json.is_file():
            try:
                metadata = json.loads(run_json.read_text())
            except (json.JSONDecodeError, OSError):
                metadata = {}
            class_names = tuple(metadata.get("class_names", ()))
            status = metadata.get("status")
            test = metadata.get("test") or {}
            test_mean_dice = (test.get("metrics") or {}).get("mean_dice")
            spatial_strategy = metadata.get("spatial_strategy")
        # OCT analysis never tiles (oct_run_analysis.py hardcodes roi_size=
        # None) -- OCT training doesn't record spatial_strategy at all since
        # it's always full-projection. Fundus analysis only tiles when the
        # run's own recorded spatial_strategy is exactly "sliding" (see the
        # matching check in run_analysis.py/specialist_pair_analysis.py).
        inference_mode = (
            "full_frame" if modality == "oct" or spatial_strategy != "sliding"
            else "sliding_window_512"
        )
        checkpoints = tuple(sorted(item.name for item in path.glob("*.pt")))
        return TrainingRunInfo(
            name=name, path=path, modality=modality, task=task,
            class_names=class_names, checkpoints=checkpoints, status=status,
            test_mean_dice=test_mean_dice, spatial_strategy=spatial_strategy,
            inference_mode=inference_mode,
        )

    def list(self, category: str) -> tuple[TrainingRunInfo, ...]:
        if category not in self.CATEGORIES:
            raise ValueError(f"category must be one of {self.CATEGORIES}")
        modality, task = category.split("_", 1)
        return tuple(run for run in self._runs if run.modality == modality and run.task == task)

    def get(self, category: str, name: str) -> TrainingRunInfo:
        matches = [run for run in self.list(category) if run.name == name]
        if not matches:
            available = [run.name for run in self.list(category)]
            raise KeyError(f"{name!r} not found in category {category!r}; available: {available}")
        return matches[0]

    def table(self) -> list[dict]:
        """One row per discovered run -- for a quick notebook overview."""
        return [
            {
                "category": f"{run.modality}_{run.task}", "name": run.name,
                "class_names": run.class_names, "checkpoints": run.checkpoints,
                "status": run.status, "test_mean_dice": run.test_mean_dice,
                "inference_mode": run.inference_mode,
            }
            for run in sorted(self._runs, key=lambda run: (run.modality, run.task, run.name))
        ]
