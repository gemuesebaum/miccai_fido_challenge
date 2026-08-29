"""Leakage-resistant scenario-grouped dataset splitting."""

from __future__ import annotations


def grouped_scenario_split(
    case_ids: tuple[str, ...] | list[str],
    *,
    validation_scenarios: tuple[str, ...] | list[str],
) -> tuple[list[int], list[int]]:
    validation = {name.casefold() for name in validation_scenarios}
    if not validation:
        raise ValueError("at least one validation scenario is required")
    train, valid = [], []
    for index, case_id in enumerate(case_ids):
        try:
            scenario, _ = case_id.rsplit("_", 1)
        except ValueError as error:
            raise ValueError(f"case ID has no scenario/frame boundary: {case_id}") from error
        (valid if scenario.casefold() in validation else train).append(index)
    if not train or not valid:
        raise ValueError("scenario split must produce non-empty training and validation sets")
    return train, valid
