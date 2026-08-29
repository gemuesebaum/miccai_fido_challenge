import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from fido_pipeline.data import SegmentedFidoDataset


def _write_case(root: Path, case_id: str = "scenario_01_0001") -> None:
    projection = np.zeros((5, 2, 4), dtype=np.float16)
    stereo = np.zeros((5, 4, 4), dtype=np.float16)
    projection[0, 0, 0] = 0.8
    projection[2, 1, 3] = 0.9
    stereo[0, 0, 0] = 0.8
    stereo[2, 3, 3] = 0.9
    for modality, probabilities in (("projection", projection), ("stereo", stereo)):
        probability_dir = root / modality / "probabilities"
        image_dir = root / modality / "pngs"
        probability_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        np.savez(probability_dir / f"{case_id}.npz", probability=probabilities)
        height, width = probabilities.shape[1:]
        binary = np.zeros((height, width, 3), dtype=np.uint8)
        binary[..., 1] = 255
        Image.fromarray(binary).save(image_dir / f"{case_id}__binary.png")
        Image.fromarray(binary // 2).save(image_dir / f"{case_id}__probability.png")
    transforms = root / "ground_truth_transformations"
    transforms.mkdir(parents=True, exist_ok=True)
    (transforms / f"{case_id}.json").write_text(
        json.dumps({"matrix": np.eye(3).tolist()}), encoding="utf-8"
    )


def test_indexes_and_lazily_loads_complete_case(tmp_path: Path) -> None:
    _write_case(tmp_path)
    dataset = SegmentedFidoDataset(tmp_path)

    assert len(dataset) == 1
    assert dataset.scenarios == ("scenario_01",)
    case = dataset.find("scenario_01_0001")
    assert case.projection_probability.shape == (5, 2, 4)
    assert case.stereo_probability.shape == (5, 4, 4)
    assert case.projection_probability.dtype == np.float32
    assert dataset.case_ids == ("scenario_01_0001",)


def test_find_accepts_case_and_zero_padding_aliases(tmp_path: Path) -> None:
    _write_case(tmp_path, case_id="Scenario_01_00001")
    dataset = SegmentedFidoDataset(tmp_path)
    assert dataset.find("scenario_01_0001").case_id == "Scenario_01_00001"


def test_builds_resized_rgb_and_selected_class_pairs(tmp_path: Path) -> None:
    _write_case(tmp_path)
    case = SegmentedFidoDataset(tmp_path)[0]

    fixed, moving = case.matching_pair(kind="binary", projection_shape=(4, 4))
    assert fixed.shape == moving.shape == (4, 4, 3)
    selected_fixed, selected_moving = case.class_pair(
        ("vessels", "forceps"), threshold=0.5, projection_shape=(4, 4)
    )
    assert selected_fixed.shape == selected_moving.shape == (4, 4, 3)
    assert selected_fixed[0, 0].tolist() == [255, 255, 255]
    assert selected_moving.max() == 255


def test_bilateral_presence_removes_unmatched_semantic_classes(tmp_path: Path) -> None:
    _write_case(tmp_path)
    case = SegmentedFidoDataset(tmp_path)[0]
    # Remove forceps only from stereo, leaving it present in projection.
    case.stereo_probability[2] = 0
    assert case.shared_classes(threshold=0.5) == ("vessels",)
    fixed, moving = case.class_pair(
        ("vessels", "forceps"),
        threshold=0.5,
        require_bilateral_presence=True,
        projection_shape=(4, 4),
    )
    # The unmatched projection forceps at the bottom-right must not be rendered.
    assert moving[-1, -1].tolist() == [0, 0, 0]
    assert fixed.max() == moving.max() == 255


def test_converts_projection_pixels_to_exported_normalized_coordinates(tmp_path: Path) -> None:
    _write_case(tmp_path)
    case = SegmentedFidoDataset(tmp_path)[0]
    transform = case.projection_pixel_to_stereo((4, 4))

    points = np.array([[[0.0, 0.0], [4.0, 4.0]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(points, transform)[0]
    np.testing.assert_allclose(mapped, [[1.0, -1.0], [-1.0, 1.0]])


def test_strict_mode_rejects_unpaired_cases(tmp_path: Path) -> None:
    _write_case(tmp_path)
    np.savez(
        tmp_path / "projection" / "probabilities" / "scenario_02_0001.npz",
        probability=np.zeros((5, 2, 4), dtype=np.float16),
    )
    with pytest.raises(ValueError, match="unpaired segmentation cases"):
        SegmentedFidoDataset(tmp_path)
