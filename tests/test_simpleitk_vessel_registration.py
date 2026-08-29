import cv2
import numpy as np
import pytest

pytest.importorskip("SimpleITK")

from fido_pipeline.registration import SimpleITKVesselRegistrar


def test_simpleitk_distance_registration_recovers_translation() -> None:
    moving = np.zeros((64, 64), dtype=np.float32)
    moving[20:40, 15:20] = 1
    moving[30:35, 10:45] = 1
    fixed = np.zeros_like(moving)
    fixed[25:45, 22:27] = 1
    fixed[35:40, 17:52] = 1
    result = SimpleITKVesselRegistrar(
        transform="affine", metric="mean_squares", optimizer="regular_step",
        shrink_factors=(4, 2, 1), smoothing_sigmas=(2, 1, 0),
        maximum_iterations=60, learning_rate=1.0,
    ).register(fixed, moving)

    assert result.success
    point = cv2.perspectiveTransform(
        np.array([[[15.0, 20.0]]], dtype=np.float32), result.homography
    )[0, 0]
    np.testing.assert_allclose(point, [22, 25], atol=0.25)
    assert result.diagnostics["optimizer_iterations"] <= 60


def test_simpleitk_rescales_moving_coordinates_to_fixed_canvas() -> None:
    moving = np.zeros((32, 32), dtype=np.float32)
    fixed = np.zeros((64, 64), dtype=np.float32)
    moving[8:24, 8:24] = 1
    fixed[16:48, 16:48] = 1
    result = SimpleITKVesselRegistrar(
        transform="similarity", optimizer="powell",
        shrink_factors=(2, 1), smoothing_sigmas=(1, 0), maximum_iterations=10,
    ).register(fixed, moving)
    np.testing.assert_allclose(result.homography, np.diag([2, 2, 1]), atol=0.05)
