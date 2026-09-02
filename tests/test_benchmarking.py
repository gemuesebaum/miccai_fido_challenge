import json

import numpy as np
import pytest
from types import SimpleNamespace

from fido_pipeline.benchmarking import (
    BenchmarkRunAnalyzer,
    BenchmarkRunComparator,
    JsonlBenchmarkRecorder,
    RecipeRegistry,
    select_case_ids,
    ChallengePipelineBenchmarkRunner,
)
from fido_pipeline.benchmarking.hpo import MaskRegistrationHPO
from test_fido_dataset import build_case


def test_generic_pipeline_runner_records_queryable_case_outputs(tmp_path):
    raw = tmp_path / "raw"; build_case(raw)

    class Pipeline:
        def predict(self, oct_volume, fundus_image):
            return SimpleNamespace(
                homography=np.eye(3), success=True, runtime_ms=12.,
                diagnostics={"source": "fake"}, registration=None,
            )

    output = tmp_path / "benchmark"
    summary = ChallengePipelineBenchmarkRunner(
        Pipeline(), raw_root=raw, output_directory=output,
        name="candidate", progress_interval=0,
    ).run()
    assert summary["case_count"] == 1
    assert summary["mean_auc"] == 1
    assert summary["failed_case_ids"] == []
    assert (output / "cases.jsonl").is_file()
    assert (output / "cases.csv").is_file()
    assert (output / "failures.json").is_file()
    analyzed = BenchmarkRunAnalyzer(output).summary("candidate")
    assert analyzed["mean_fido_auc"] == 1
    assert analyzed["pass_rate_20px"] == 1


def record(case_id, recipe, error, *, runtime=1000, confidence=.8, dice=.9):
    passes = {"10": error <= 10, "20": error <= 20}
    return {
        "case_id": case_id,
        "recipe": recipe,
        "success": True,
        "method": "refined",
        "runtime_ms": runtime - 10,
        "case_wall_runtime_ms": runtime,
        "final_homography": np.eye(3).tolist(),
        "initial_homography": np.eye(3).tolist(),
        "final_evaluation": {
            "mean_corner_error_px": error,
            "pass_thresholds": passes,
            "fido_auc": float(error <= 20),
        },
        "initial_evaluation": {
            "mean_corner_error_px": error + 2,
            "pass_thresholds": passes,
            "fido_auc": float(error <= 20),
        },
        "correspondence_diagnostics": {"selected_median_confidence": confidence},
        "candidates": [{
            "method": "refined",
            "diagnostics": {"mean_dice_before": dice - .1, "mean_dice_after": dice},
        }],
    }


def write_run(path, rows):
    path.mkdir()
    (path / "cases.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_recorder_resume_tracks_completed_pairs(tmp_path):
    with JsonlBenchmarkRecorder(tmp_path) as recorder:
        recorder.write(record("one", "recipe", 5))
    with JsonlBenchmarkRecorder(tmp_path, resume=True) as recorder:
        assert recorder.has("one", "recipe")
        assert not recorder.has("two", "recipe")
        recorder.write(record("two", "recipe", 25))
    assert len((tmp_path / "cases.jsonl").read_text().splitlines()) == 2


def test_analyzer_summarizes_accuracy_and_time(tmp_path):
    write_run(tmp_path / "run", [
        record("one", "recipe", 5, runtime=900),
        record("two", "recipe", 25, runtime=1100),
    ])
    summary = BenchmarkRunAnalyzer(tmp_path / "run").summary("recipe")
    assert summary["pass_rate_10px"] == .5
    assert summary["pass_rate_20px"] == .5
    assert summary["mean_corner_error_px"] == 15
    assert summary["total_case_wall_runtime_ms"] == 2000
    assert summary["dice_improved_fraction"] == 1


def test_comparator_is_paired_by_case_id(tmp_path):
    write_run(tmp_path / "first", [record("one", "a", 5), record("two", "a", 30)])
    write_run(tmp_path / "second", [record("two", "b", 10), record("one", "b", 6)])
    comparator = BenchmarkRunComparator({"first": tmp_path / "first", "second": tmp_path / "second"})
    result = comparator.paired_comparison(
        "first", "second", first_recipe="a", second_recipe="b", bootstrap_samples=100
    )
    assert result["paired_cases"] == 2
    assert result["first_wins"] == 1
    assert result["second_wins"] == 1
    assert result["second_pass_rate_20px"] == 1


def test_default_registry_is_bounded_refinement_screen():
    registry = RecipeRegistry()
    assert 10 <= len(registry.names) <= 22
    assert "binary_baseline" in registry.names
    assert "hpo_winner_auc06656" in registry.names
    assert "hpo_winner_auc06740" in registry.names
    assert "tta_step45" in registry.names
    assert "roma_precise_if_better" in registry.names
    assert "dice_512_it120_lr050" in registry.names
    assert all(registry.specification(name).representation == "binary" for name in registry.names)
    assert all(registry.specification(name).device == "auto" for name in registry.names)


def test_fixed_hpo_winners_preserve_reported_parameters():
    registry = RecipeRegistry()
    first = registry.specification("hpo_winner_auc06656")
    latest = registry.specification("hpo_winner_auc06740")
    assert first.top_fraction == pytest.approx(0.5723283690762143)
    assert first.dice_iterations == 220
    assert dict(first.dice_class_weights)["vessels"] == pytest.approx(4.9737287255568905)
    assert latest.top_fraction == pytest.approx(0.6905390123985046)
    assert latest.reprojection_threshold_px == pytest.approx(22.425237327402055)
    assert latest.dice_iterations == 320
    assert dict(latest.dice_class_weights)["vessels"] == pytest.approx(7.32038031528287)


def test_scenario_systematic_subset_is_deterministic_and_balanced():
    ids = [f"Scenario_01_{i:05d}" for i in range(10)] + [
        f"Scenario_02_{i:05d}" for i in range(10)
    ]
    first = select_case_ids(ids, size=6, seed=4)
    second = select_case_ids(ids, size=6, seed=4)
    assert first.case_ids == second.case_ids
    assert len(first.case_ids) == 6
    assert sum(case.startswith("Scenario_01") for case in first.case_ids) == 3
    assert sum(case.startswith("Scenario_02") for case in first.case_ids) == 3


def test_reference_subset_persists_difficulty_strata(tmp_path):
    run = tmp_path / "reference"; run.mkdir()
    ids = [f"Scenario_01_{i:05d}" for i in range(8)] + [
        f"Scenario_02_{i:05d}" for i in range(8)
    ]
    rows = []
    for index, case_id in enumerate(ids):
        error = (2, 7, 15, 30)[index % 4]
        row = record(case_id, "binary_union_dice", error, confidence=.02 + index / 100)
        rows.append(row)
    (run / "cases.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    subset = select_case_ids(
        ids, size=12, seed=3, reference_run=run,
        reference_recipe="binary_union_dice",
    )
    assert len(subset.case_ids) == 12
    assert subset.metadata["method"] == "scenario_error_confidence_stratified"
    assert subset.metadata["stratum_counts"]


class _FixedTrial:
    number = 7

    def suggest_categorical(self, name, choices):
        return "precise"

    def suggest_float(self, name, low, high, **kwargs):
        return (low * high) ** .5 if kwargs.get("log") else (low + high) / 2

    def suggest_int(self, name, low, high, **kwargs):
        step = kwargs.get("step", 1)
        return low + ((high - low) // (2 * step)) * step


def test_hpo_search_keeps_screening_rejections_fixed(tmp_path):
    hpo = object.__new__(MaskRegistrationHPO)
    hpo.device = "auto"
    specification = hpo._suggest(_FixedTrial())
    assert specification.representation == "binary"
    assert specification.roma_setting == "precise"
    assert specification.roma_precise_confirmation is False
    assert specification.tta_rotations == (0, 90, 180, 270)
    assert not specification.tta_horizontal_flip
    assert not specification.tta_vertical_flip
    assert specification.dice_optimization_shape == (512, 512)
    assert .45 <= specification.top_fraction <= .70
    assert 180 <= specification.dice_iterations <= 320
    assert 4 <= dict(specification.dice_class_weights)["vessels"] <= 8
