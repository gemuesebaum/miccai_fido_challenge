import numpy as np
import pytest

from fido_pipeline.data import FidoCase, VolumeGeometry
from fido_pipeline.enface import ProjectionBank, ProjectionGenerator, ProjectionSpec


def make_case() -> FidoCase:
    depth_ramp = np.arange(8, dtype=np.float32)[:, None, None]
    volume = np.broadcast_to(depth_ramp, (8, 12, 16)).copy()
    return FidoCase("synthetic", volume, np.zeros((20, 24, 3), dtype=np.uint8))


def test_projection_bank_contract() -> None:
    results = ProjectionBank().generate(make_case())
    assert len(results) == 11
    for result in results:
        assert result.image.shape == (12, 16)
        assert result.image.dtype == np.float32
        assert 0 <= result.image.min() <= result.image.max() <= 1
        assert result.runtime_ms >= 0


def test_slab_depth_indices() -> None:
    result = ProjectionGenerator(ProjectionSpec("middle", "mean", 0.25, 0.75)).generate(make_case())
    assert result.diagnostics["axial_indices"] == (2, 6)


def test_invalid_slab() -> None:
    with pytest.raises(ValueError, match="depth interval"):
        ProjectionSpec("bad", "mean", 0.8, 0.2)


def test_robust_bscan_offset_reduces_stripes_and_preserves_dark_feature() -> None:
    volume = np.broadcast_to(
        np.linspace(20, 80, 12, dtype=np.float32)[None, :, None], (8, 12, 16)
    ).copy()
    volume += np.array([0, 15, -8, 12, -10, 9, -5, 0], np.float32)[:, None, None]
    volume[:, :, 7] -= 12  # localized vessel-like dark shadow
    case = FidoCase(
        "striped", volume, np.zeros((20, 20, 3), np.uint8),
        geometry=VolumeGeometry(axis_order=("slow_scan", "axial", "fast_scan"), expected_shape=None),
    )
    raw = ProjectionGenerator(ProjectionSpec("raw", "mean")).generate(case).image
    corrected = ProjectionGenerator(ProjectionSpec(
        "corrected", "mean", bscan_normalization="robust_offset",
        bscan_smoothing_sigma=1.5,
    )).generate(case).image
    assert np.std(corrected.mean(axis=1)) < np.std(raw.mean(axis=1))
    assert corrected[:, 7].mean() < corrected[:, [6, 8]].mean()


def test_xoct_adapter_with_backend_double() -> None:
    from fido_pipeline.enface import XOCTGenerator

    class Backend:
        def predict(self, normalized_volume):
            assert normalized_volume.shape == (256, 256, 256)
            return ((normalized_volume + 1) / 2).astype(np.float32)

    result = XOCTGenerator(Backend()).generate(make_case())
    assert result.image.shape == (12, 16)
    assert result.method == "xoct_mean"
    assert result.diagnostics["model_shape"] == (256, 256, 256)


def test_xoct_checkpoint_manager_is_lazy(tmp_path) -> None:
    from fido_pipeline.enface import XOCTCheckpointManager

    manager = XOCTCheckpointManager(tmp_path)
    with pytest.raises(FileNotFoundError, match="absent"):
        manager.resolve("3m", download=False)
    checkpoint = manager.path("3m")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"x" * 2048)
    assert manager.resolve("3m", download=False) == checkpoint
    with pytest.raises(ValueError, match="3m.*6m"):
        manager.path("invalid")
