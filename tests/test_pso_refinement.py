import math

import cv2
import numpy as np
import pytest

from fido_pipeline.registration import SimilarityPSOBounds, SimilarityPSOHomographyRefiner
from fido_pipeline.registration.baseclass import RegistrationResult


def _rotated_scaled_blob(theta_deg: float, scale: float, tx: float, ty: float, size: int = 64):
    moving = np.zeros((1, size, size), dtype=np.float32)
    cv2.ellipse(moving[0], (size // 2 - 6, size // 2 + 6), (14, 8), 20, 0, 360, 1.0, -1)
    theta = math.radians(theta_deg)
    matrix = np.array([
        [scale * np.cos(theta), -scale * np.sin(theta), tx],
        [scale * np.sin(theta), scale * np.cos(theta), ty],
        [0, 0, 1],
    ])
    fixed = np.zeros((1, size, size), dtype=np.float32)
    fixed[0] = cv2.warpPerspective(moving[0], matrix, (size, size))
    return fixed, moving, matrix


def test_pso_recovers_known_similarity_transform_from_a_bad_initial_guess() -> None:
    fixed, moving, _true = _rotated_scaled_blob(theta_deg=25.0, scale=1.3, tx=12.0, ty=-8.0)
    initial = RegistrationResult(np.eye(3), "bad_init", 0.0, True)
    bounds = SimilarityPSOBounds(
        translation_x_px=40.0, translation_y_px=40.0, rotation_deg=90.0, scale_ratio_range=(0.5, 2.0),
    )
    refiner = SimilarityPSOHomographyRefiner(
        bounds=bounds, swarm_size=96, max_iters=60, n_swarms=2,
        optimization_shape=(48, 48), device="cpu", random_seed=0,
    )
    result = refiner.refine(initial, fixed, moving)
    assert result.success
    assert result.method == "similarity_pso_dice"
    assert result.diagnostics["mean_dice_after"] > result.diagnostics["mean_dice_before"]
    assert result.diagnostics["mean_dice_after"] > 0.7


def test_bounds_parse_from_suggested_pso_bounds_schema() -> None:
    suggestion = {
        "cases": 40, "percentile": 95.0, "margin": 1.2,
        "bounds": {
            "translation_x_px": {"±": 1239.68},
            "translation_y_px": {"±": 1627.47},
            "rotation_deg": {"±": 214.57},
            "scale_x": {"scale_ratio_range": [0.4169, 2.3985]},
        },
    }
    bounds = SimilarityPSOBounds.from_suggested_pso_bounds(suggestion["bounds"])
    assert bounds.translation_x_px == pytest.approx(1239.68)
    assert bounds.translation_y_px == pytest.approx(1627.47)
    assert bounds.rotation_deg == pytest.approx(214.57)
    assert bounds.scale_ratio_range == pytest.approx((0.4169, 2.3985))


def test_invalid_scale_ratio_range_raises() -> None:
    fixed, moving, _ = _rotated_scaled_blob(theta_deg=0.0, scale=1.0, tx=0.0, ty=0.0)
    initial = RegistrationResult(np.eye(3), "identity", 0.0, True)
    bounds = SimilarityPSOBounds(
        translation_x_px=10.0, translation_y_px=10.0, rotation_deg=10.0, scale_ratio_range=(1.5, 2.0),
    )
    refiner = SimilarityPSOHomographyRefiner(bounds=bounds, swarm_size=8, max_iters=2, device="cpu")
    with pytest.raises(ValueError, match="scale_ratio_range"):
        refiner.refine(initial, fixed, moving)


@pytest.mark.parametrize("bad_kwarg", [{"swarm_size": 0}, {"max_iters": 0}, {"n_swarms": 0}])
def test_non_positive_sizes_raise(bad_kwarg) -> None:
    bounds = SimilarityPSOBounds(
        translation_x_px=10.0, translation_y_px=10.0, rotation_deg=10.0, scale_ratio_range=(0.5, 2.0),
    )
    with pytest.raises(ValueError):
        SimilarityPSOHomographyRefiner(bounds=bounds, **bad_kwarg)
