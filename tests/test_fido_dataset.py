import json

import numpy as np
import pytest
from PIL import Image

from fido_pipeline.data import FidoDataset


def build_case(root, *, depth=4, size=6):
    scenario = root / "Task 2" / "scenario_a"
    volume = scenario / "iOCT Microscope" / "Volume" / "00001"
    stereo = scenario / "Stereo Left" / "00001"
    numerical = scenario / "Numerical"
    volume.mkdir(parents=True)
    stereo.mkdir(parents=True)
    numerical.mkdir(parents=True)
    for index in range(depth):
        Image.fromarray(np.full((size, size), index, dtype=np.uint8)).save(volume / f"{index:03}.png")
    Image.fromarray(np.zeros((12, 14, 3), dtype=np.uint8)).save(stereo / "microscope.png")
    (numerical / "00001.json").write_text(
        json.dumps({"Ground Truth": {"Task 2": np.eye(3).tolist()}}), encoding="utf-8"
    )


def test_official_directory_reader(tmp_path) -> None:
    build_case(tmp_path)
    dataset = FidoDataset(tmp_path)
    assert len(dataset) == 1
    case = dataset[0]
    assert case.case_id == "scenario_a_00001"
    assert case.oct_volume.shape == (4, 6, 6)
    assert case.microscope_image.shape == (12, 14, 3)
    assert np.array_equal(case.ground_truth, np.eye(3))
    assert case.geometry.axis_order == ("slow_scan", "axial", "fast_scan")


def test_fido_enface_collapses_axial_axis(tmp_path) -> None:
    from fido_pipeline.enface import ProjectionGenerator, ProjectionSpec

    build_case(tmp_path, depth=4, size=6)
    case = FidoDataset(tmp_path)[0]
    result = ProjectionGenerator(ProjectionSpec("mean", "mean")).generate(case)
    assert result.image.shape == (4, 6)
    assert result.diagnostics["axial_axis"] == 1


def test_strict_shape_contract(tmp_path) -> None:
    build_case(tmp_path)
    dataset = FidoDataset(tmp_path, strict_shapes=True, expected_microscope_shape=(12, 14))
    with pytest.raises(ValueError, match="Unexpected OCT shape"):
        _ = dataset[0]
