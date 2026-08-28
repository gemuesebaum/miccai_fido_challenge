import numpy as np
import pytest

from fido_pipeline.segmentation import DarkVesselSegmenter


def test_dark_vessel_segmenter_finds_dark_line_on_bright_background():
    image = np.full((128, 128), 0.75, dtype=np.float32)
    image[:, 62:66] = 0.15
    rng = np.random.default_rng(3)
    image += rng.normal(0, 0.015, image.shape).astype(np.float32)
    result = DarkVesselSegmenter(
        vessel_diameters=(5, 9, 15), adaptive_block_size=31,
        adaptive_c=2, minimum_component_area=10,
    ).generate(image)
    assert result.kind == "dark_vessel_adaptive_mask"
    assert result.image.dtype == np.float32
    assert set(np.unique(result.image)) <= {0.0, 1.0}
    assert result.image[:, 62:66].mean() > result.image[:, :30].mean()


def test_dark_vessel_segmenter_validates_adaptive_window():
    with pytest.raises(ValueError, match="odd integer"):
        DarkVesselSegmenter(adaptive_block_size=20)
