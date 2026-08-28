import numpy as np

from fido_pipeline.matching import RoMaV2Matcher


class _Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class _MockRoMa:
    def apply_setting(self, setting):
        self.setting = setting

    def match(self, fixed, moving):
        assert fixed.shape == (8, 10, 3)
        assert moving.shape == (4, 12, 3)
        assert fixed.dtype == moving.dtype == np.uint8
        return {"dense": True}

    def sample(self, dense, count):
        assert dense == {"dense": True}
        return _Tensor([[0, 0, 1, 1]]), _Tensor([0.9]), None, None

    def to_pixel_coordinates(self, matches, *shape):
        assert shape == (8, 10, 4, 12)
        return _Tensor([[2, 3]]), _Tensor([[7, 1]])


def test_romav2_adapter_converts_images_and_returns_project_contract():
    matcher = RoMaV2Matcher(model=_MockRoMa(), num_correspondences=20, setting="turbo")
    assert matcher.model.balanced_sampling is True
    result = matcher.match(
        np.zeros((8, 10, 3), dtype=np.uint8),
        np.linspace(0, 1, 48, dtype=np.float32).reshape(4, 12),
    )
    np.testing.assert_array_equal(result.points_fixed, [[2, 3]])
    np.testing.assert_array_equal(result.points_moving, [[7, 1]])
    np.testing.assert_allclose(result.confidence, [0.9])
    assert result.method == "romav2-turbo"
