import numpy as np
import pytest
from PIL import Image

from fido_pipeline.data import FidoCase, load_case


def test_case_validation() -> None:
    case = FidoCase("case", np.zeros((8, 12, 16)), np.zeros((20, 24, 3)))
    assert case.oct_volume.shape == (8, 12, 16)
    with pytest.raises(ValueError, match="D×H×W"):
        FidoCase("bad", np.zeros((12, 16)), np.zeros((20, 24, 3)))


def test_load_case(tmp_path) -> None:
    volume = np.arange(8 * 12 * 16, dtype=np.uint16).reshape(8, 12, 16)
    np.save(tmp_path / "volume.npy", volume)
    Image.fromarray(np.zeros((20, 24, 3), dtype=np.uint8)).save(tmp_path / "fundus.png")
    case = load_case(tmp_path / "volume.npy", tmp_path / "fundus.png")
    assert np.array_equal(case.oct_volume, volume)
    assert case.microscope_image.shape == (20, 24, 3)

