import numpy as np
import torch

from fido_pipeline.matching import SIFTLightGlueMatcher


class _Module:
    def eval(self):
        return self

    def to(self, device):
        return self


class _Extractor(_Module):
    def __init__(self):
        self.calls = 0

    def extract(self, image, resize=None):
        self.calls += 1
        points = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        return {"keypoints": points}


class _Matcher(_Module):
    def __call__(self, data):
        return {
            "matches": torch.tensor([[[0, 1], [1, 0]]]),
            "scores": torch.tensor([[0.8, 0.6]]),
        }


def test_sift_lightglue_adapter_returns_common_contract():
    adapter = SIFTLightGlueMatcher(
        extractor=_Extractor(), matcher=_Matcher(), device="cpu", resize=None
    )
    result = adapter.match(
        np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.float32)
    )
    np.testing.assert_array_equal(result.points_fixed, [[1, 2], [3, 4]])
    np.testing.assert_array_equal(result.points_moving, [[3, 4], [1, 2]])
    np.testing.assert_allclose(result.confidence, [0.8, 0.6])
    assert result.method == "sift-lightglue"
