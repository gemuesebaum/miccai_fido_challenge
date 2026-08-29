"""Deterministic representative subsets for fast recipe screening."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .analysis import load_records
from .models import BenchmarkCase


@dataclass(frozen=True, slots=True)
class BenchmarkSubset:
    cases: tuple[BenchmarkCase, ...]
    metadata: dict


@dataclass(frozen=True, slots=True)
class CaseIdSubset:
    case_ids: tuple[str, ...]
    metadata: dict


@dataclass(frozen=True, slots=True)
class _CaseStub:
    case_id: str


def select_case_ids(
    case_ids: Sequence[str],
    *,
    size: int | None,
    seed: int = 0,
    reference_run: str | Path | None = None,
    reference_recipe: str = "binary_union_dice",
) -> CaseIdSubset:
    subset = select_benchmark_subset(
        tuple(_CaseStub(str(case_id)) for case_id in case_ids),  # type: ignore[arg-type]
        size=size, seed=seed, reference_run=reference_run,
        reference_recipe=reference_recipe,
    )
    return CaseIdSubset(tuple(case.case_id for case in subset.cases), subset.metadata)


def select_benchmark_subset(
    cases: Sequence[BenchmarkCase],
    *,
    size: int | None,
    seed: int = 0,
    reference_run: str | Path | None = None,
    reference_recipe: str = "binary_union_dice",
) -> BenchmarkSubset:
    """Select a fixed scenario/difficulty-diverse subset.

    With a reference run, strata combine scenario, official error band, and
    RoMa median-confidence tertile. Without one, cases are selected evenly
    over frame order inside every scenario. This is a screening subset, not an
    unbiased replacement for final full-dataset evaluation.
    """
    cases = tuple(cases)
    if not cases:
        raise ValueError("cannot sample an empty benchmark")
    if size is None or size >= len(cases):
        return BenchmarkSubset(cases, {
            "method": "all", "requested_size": size, "selected_size": len(cases),
            "seed": seed, "case_ids": [case.case_id for case in cases],
        })
    if size <= 0:
        raise ValueError("sample size must be positive")
    if reference_run is None:
        selected = _scenario_systematic(cases, size)
        method, strata = "scenario_systematic", None
    else:
        selected, strata = _reference_stratified(
            cases, size, seed, reference_run, reference_recipe
        )
        method = "scenario_error_confidence_stratified"
    return BenchmarkSubset(tuple(selected), {
        "method": method,
        "requested_size": size,
        "selected_size": len(selected),
        "seed": seed,
        "reference_run": None if reference_run is None else str(Path(reference_run)),
        "reference_recipe": None if reference_run is None else reference_recipe,
        "stratum_counts": strata,
        "case_ids": [case.case_id for case in selected],
    })


def _scenario(case: BenchmarkCase) -> str:
    pair = getattr(case, "pair", None)
    metadata = getattr(pair, "metadata", {})
    return str(metadata.get("scenario", case.case_id.rsplit("_", 1)[0]))


def _scenario_systematic(cases, size):
    groups: dict[str, list[BenchmarkCase]] = {}
    for case in cases:
        groups.setdefault(_scenario(case), []).append(case)
    allocation = _allocate({key: len(value) for key, value in groups.items()}, size)
    selected = []
    for scenario in sorted(groups):
        group = sorted(groups[scenario], key=lambda case: case.case_id)
        count = allocation[scenario]
        indices = np.linspace(0, len(group) - 1, count, dtype=int)
        selected.extend(group[index] for index in dict.fromkeys(indices))
    return selected


def _reference_stratified(cases, size, seed, source, recipe):
    records = {
        row["case_id"]: row for row in load_records(source)
        if row.get("recipe") == recipe
    }
    missing = [case.case_id for case in cases if case.case_id not in records]
    if missing:
        raise ValueError(
            f"reference recipe {recipe!r} is missing {len(missing)} candidate cases; "
            f"first missing ID: {missing[0]}"
        )
    confidence = np.asarray([
        float(records[case.case_id].get("correspondence_diagnostics", {}).get(
            "selected_median_confidence", 0.0
        )) for case in cases
    ])
    q1, q2 = np.quantile(confidence, (1 / 3, 2 / 3))

    def key(case):
        row = records[case.case_id]
        error = float(row["final_evaluation"]["mean_corner_error_px"])
        error_band = "excellent" if error <= 5 else "good" if error <= 10 else "borderline" if error <= 20 else "fail"
        value = float(row.get("correspondence_diagnostics", {}).get("selected_median_confidence", 0.0))
        confidence_band = "low" if value <= q1 else "middle" if value <= q2 else "high"
        return (_scenario(case), error_band, confidence_band)

    groups: dict[tuple[str, str, str], list[BenchmarkCase]] = {}
    for case in cases:
        groups.setdefault(key(case), []).append(case)
    rng = np.random.default_rng(seed)
    for group in groups.values():
        rng.shuffle(group)
    # Round-robin gives rare failures and borderline cases a voice while the
    # fixed seed ensures every recipe sees exactly the same individuals.
    selected, depth = [], 0
    keys = sorted(groups)
    while len(selected) < size:
        added = False
        for group_key in keys:
            group = groups[group_key]
            if depth < len(group):
                selected.append(group[depth]); added = True
                if len(selected) == size:
                    break
        if not added:
            break
        depth += 1
    counts: dict[str, int] = {}
    for case in selected:
        label = "/".join(key(case))
        counts[label] = counts.get(label, 0) + 1
    return selected, counts


def _allocate(populations: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation with at least one case per scenario."""
    if total < len(populations):
        raise ValueError(
            f"sample size {total} is smaller than the {len(populations)} scenarios"
        )
    population = sum(populations.values())
    raw = {key: total * count / population for key, count in populations.items()}
    allocation = {key: min(count, max(1, int(np.floor(raw[key])))) for key, count in populations.items()}
    while sum(allocation.values()) < total:
        candidates = [key for key in populations if allocation[key] < populations[key]]
        key = max(candidates, key=lambda item: (raw[item] - allocation[item], populations[item]))
        allocation[key] += 1
    while sum(allocation.values()) > total:
        candidates = [key for key in populations if allocation[key] > 1]
        key = min(candidates, key=lambda item: (raw[item] - allocation[item], populations[item]))
        allocation[key] -= 1
    return allocation
