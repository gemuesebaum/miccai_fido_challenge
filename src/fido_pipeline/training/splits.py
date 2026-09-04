"""Leakage-resistant scenario-grouped dataset splitting."""

from __future__ import annotations

import numpy as np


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


def hybrid_scenario_train_validation_test_split(
    case_ids: tuple[str, ...] | list[str], *,
    test_scenarios: tuple[str, ...] | list[str],
    validation_fraction: float = .15, seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Hold out complete test scenarios and sample validation within every other one.

    Sampling separately inside each development scenario gives validation broad
    scenario/tool coverage while the complete test scenario remains genuinely
    unseen. FIDO frames are independent samples, so temporal blocking is neither
    necessary nor desirable here.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    test = {name.casefold() for name in test_scenarios}
    if not test:
        raise ValueError("at least one test scenario is required")
    development: dict[str, list[int]] = {}
    test_indices: list[int] = []
    for index, case_id in enumerate(case_ids):
        try:
            scenario, _ = case_id.rsplit("_", 1)
        except ValueError as error:
            raise ValueError(f"case ID has no scenario/frame boundary: {case_id}") from error
        normalized = scenario.casefold()
        if normalized in test:
            test_indices.append(index)
        else:
            development.setdefault(normalized, []).append(index)
    if not development or not test_indices:
        raise ValueError("hybrid split requires development and test cases")
    generator = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for scenario in sorted(development):
        indices = np.asarray(development[scenario], dtype=np.int64)
        generator.shuffle(indices)
        validation_count = min(
            len(indices) - 1,
            max(1, int(round(validation_fraction * len(indices)))),
        )
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    if not train_indices or not validation_indices:
        raise ValueError("hybrid split produced an empty training or validation set")
    return sorted(train_indices), sorted(validation_indices), sorted(test_indices)


def fraction_train_validation_split(
    case_ids: tuple[str, ...] | list[str], *,
    validation_fraction: float = .1, seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Carve a validation fraction out of every scenario; none is held out entirely.

    For a final production model there is no research value in reserving a
    whole scenario as an unseen test set -- every scenario is used for
    training, and only a per-scenario validation slice is set aside for
    checkpoint selection and threshold calibration.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    by_scenario: dict[str, list[int]] = {}
    for index, case_id in enumerate(case_ids):
        try:
            scenario, _ = case_id.rsplit("_", 1)
        except ValueError as error:
            raise ValueError(f"case ID has no scenario/frame boundary: {case_id}") from error
        by_scenario.setdefault(scenario.casefold(), []).append(index)
    generator = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for scenario in sorted(by_scenario):
        indices = np.asarray(by_scenario[scenario], dtype=np.int64)
        generator.shuffle(indices)
        validation_count = min(
            len(indices) - 1,
            max(1, int(round(validation_fraction * len(indices)))),
        )
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    if not train_indices or not validation_indices:
        raise ValueError("fraction split produced an empty training or validation set")
    return sorted(train_indices), sorted(validation_indices)
