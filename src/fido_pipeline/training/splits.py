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


def grouped_scenario_train_validation_test_split(
    case_ids: tuple[str, ...] | list[str],
    *,
    validation_scenarios: tuple[str, ...] | list[str],
    test_scenarios: tuple[str, ...] | list[str],
) -> tuple[list[int], list[int], list[int]]:
    """Split complete scenarios into disjoint train, validation, and test sets."""
    validation = {name.casefold() for name in validation_scenarios}
    test = {name.casefold() for name in test_scenarios}
    if not validation or not test:
        raise ValueError("validation and test scenario sets must both be non-empty")
    overlap = validation & test
    if overlap:
        raise ValueError(f"validation and test scenarios overlap: {sorted(overlap)}")
    train_indices, validation_indices, test_indices = [], [], []
    for index, case_id in enumerate(case_ids):
        try:
            scenario, _ = case_id.rsplit("_", 1)
        except ValueError as error:
            raise ValueError(f"case ID has no scenario/frame boundary: {case_id}") from error
        normalized = scenario.casefold()
        if normalized in validation:
            validation_indices.append(index)
        elif normalized in test:
            test_indices.append(index)
        else:
            train_indices.append(index)
    if not train_indices or not validation_indices or not test_indices:
        raise ValueError("scenario split must produce non-empty train, validation, and test sets")
    return train_indices, validation_indices, test_indices
