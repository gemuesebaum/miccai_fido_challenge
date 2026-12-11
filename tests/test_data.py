import numpy as np
import pytest

from fido_pipeline.data import (
    FidoCase,
)


def test_case_validation() -> None:
    case = FidoCase("case", np.zeros((8, 12, 16)), np.zeros((20, 24, 3)))
    assert case.oct_volume.shape == (8, 12, 16)
    with pytest.raises(ValueError, match="D×H×W"):
        FidoCase("bad", np.zeros((12, 16)), np.zeros((20, 24, 3)))


