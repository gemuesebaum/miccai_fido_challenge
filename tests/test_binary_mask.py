import numpy as np
import pytest

from fido_pipeline.segmentation import BinaryMaskGenerator


def test_binary_mask_is_exactly_zero_or_one() -> None:
    result = BinaryMaskGenerator(0.5).generate(
        np.array([[0.0, 0.49], [0.5, 1.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(result.image, [[0, 0], [1, 1]])
    assert result.image.dtype == np.float32
    assert result.diagnostics["foreground_fraction"] == 0.5


def test_binary_mask_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="threshold"):
        BinaryMaskGenerator(1.1)
