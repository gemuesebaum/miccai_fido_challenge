from pathlib import Path

import numpy as np
import pytest

from fido_pipeline.segmentation import VascXSegmenter


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    path = tmp_path / "vascx"
    (path / "vascx_models").mkdir(parents=True)
    return path


def test_vascx_accepts_rgb_and_converts_float_to_uint8(repository: Path) -> None:
    segmenter = VascXSegmenter(repository=repository)
    image = np.full((12, 16, 3), 0.5, dtype=np.float32)

    prepared = segmenter._prepare_rgb(image)

    assert prepared.shape == (12, 16, 3)
    assert prepared.dtype == np.uint8
    assert prepared[0, 0, 0] == 127


def test_vascx_rejects_grayscale_by_default(repository: Path) -> None:
    segmenter = VascXSegmenter(repository=repository)

    with pytest.raises(ValueError, match="RGB color fundus"):
        segmenter._prepare_rgb(np.zeros((12, 16), dtype=np.uint8))


def test_vascx_allows_explicit_out_of_domain_grayscale(repository: Path) -> None:
    segmenter = VascXSegmenter(repository=repository, allow_grayscale=True)

    prepared = segmenter._prepare_rgb(np.zeros((12, 16), dtype=np.uint8))

    assert prepared.shape == (12, 16, 3)


def test_vascx_detects_git_lfs_pointer(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("version https://git-lfs.github.com/spec/v1\n")

    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        VascXSegmenter._require_checkpoint(checkpoint)


def test_vascx_generate_exposes_fundus_preprocessing_switch(repository: Path) -> None:
    import inspect

    parameter = inspect.signature(VascXSegmenter.generate).parameters["fundus_preprocessing"]

    assert parameter.default is None


def test_vascx_stores_pipeline_preprocessing_policy(repository: Path) -> None:
    segmenter = VascXSegmenter(repository=repository, fundus_preprocessing=False)

    assert segmenter.fundus_preprocessing is False
