"""Stratified cannula-only cohort sampling, shared by the cannula keypoint-
registration HPO and its tool_only-baseline comparison so both arms are
evaluated on the EXACT same case_ids -- see ``scripts/cannula_registration_hpo.py``.

"Cannula-only" mirrors notebook 40's own filter (cell 6), just applied
across every scenario instead of one: cannula present, forceps absent (the
tool-only failure mode this whole investigation targets), and a GT tip
recorded in both CF and OCT (so the case actually has something to score
against -- neither pipeline arm reads the tip itself).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

from fido_pipeline.training import load_tool_keypoint_records


def cannula_only_case_ids(keypoints_path: str | Path) -> dict[str, tuple[str, ...]]:
    """case_id list per scenario satisfying the cannula-only filter above."""
    records = load_tool_keypoint_records(keypoints_path)
    by_scenario: dict[str, list[str]] = defaultdict(list)
    for case_id, record in records.items():
        cannula = record["tools"].get("cannula")
        if cannula is None or "forceps" in record["tools"]:
            continue
        if cannula.get("cf", {}).get("tip") and cannula.get("oct", {}).get("tip"):
            by_scenario[record["scenario"]].append(case_id)
    return {scenario: tuple(sorted(ids)) for scenario, ids in by_scenario.items()}


@dataclass(slots=True)
class CannulaCohortSampler:
    """Proportional-to-population stratified sample across every scenario
    that has cannula-only cases (empirically just 4: Scenario_02/05/08/10),
    not just the single held-out test scenario notebook 40's quick check
    used -- an HPO sweep needs the full-diversity picture, not one
    scenario's idiosyncrasies."""

    keypoints_path: str | Path
    seed: int = 17

    def select(self, target_size: int = 50) -> tuple[tuple[str, ...], dict]:
        by_scenario = cannula_only_case_ids(self.keypoints_path)
        total_available = sum(len(ids) for ids in by_scenario.values())
        if total_available < target_size:
            raise ValueError(
                f"only {total_available} cannula-only cases available, requested {target_size}"
            )
        scenarios = sorted(by_scenario)
        # Largest-remainder method: exact proportional share per scenario,
        # rounded down, remainder slots handed to the largest fractional
        # parts -- guarantees the sample sums to exactly target_size instead
        # of drifting off by a case or two from naive per-scenario rounding.
        raw_shares = {
            scenario: target_size * len(by_scenario[scenario]) / total_available
            for scenario in scenarios
        }
        counts = {scenario: int(raw_shares[scenario]) for scenario in scenarios}
        remainder = target_size - sum(counts.values())
        by_fraction = sorted(scenarios, key=lambda scenario: raw_shares[scenario] - counts[scenario], reverse=True)
        for scenario in by_fraction[:remainder]:
            counts[scenario] += 1

        rng = random.Random(self.seed)
        selected: list[str] = []
        for scenario in scenarios:
            pool = list(by_scenario[scenario])
            rng.shuffle(pool)
            selected.extend(pool[:counts[scenario]])
        rng.shuffle(selected)

        metadata = {
            "source": str(self.keypoints_path), "seed": self.seed, "target_size": target_size,
            "population_counts": {scenario: len(ids) for scenario, ids in by_scenario.items()},
            "sampled_counts": counts, "case_count": len(selected),
        }
        return tuple(selected), metadata
