import numpy as np

from fido_pipeline.registration import ClassAwareDiceHomographyRefiner, RegistrationResult


def test_class_aware_refiner_preserves_exact_alignment() -> None:
    fixed = np.zeros((2, 32, 32), dtype=np.float32)
    fixed[0, 5:12, 4:10] = 1
    fixed[1, 18:26, 20:29] = 1
    initial = RegistrationResult(np.eye(3), "identity", 0, True)
    result = ClassAwareDiceHomographyRefiner(
        iterations=3, learning_rate=0.01, optimization_shape=(32, 32),
        device="cpu", regularization=1.0, early_stopping_patience=None,
    ).refine(initial, fixed, fixed)
    assert result.success
    assert result.diagnostics["mean_dice_before"] == 1.0
    assert result.diagnostics["mean_dice_after"] > 0.99


def test_refiner_can_select_and_weight_classes() -> None:
    masks = np.zeros((3, 24, 24), dtype=np.float32)
    masks[0, 2:5, 2:5] = 1
    masks[1, 8:14, 9:16] = 1
    masks[2, 17:21, 3:12] = 1
    initial = RegistrationResult(np.eye(3), "identity", 0, True)
    result = ClassAwareDiceHomographyRefiner(
        iterations=1, optimization_shape=(24, 24), class_indices=(0, 2),
        class_weights=(0.25, 0.75), device="cpu", early_stopping_patience=None,
    ).refine(initial, masks, masks)
    assert result.diagnostics["selected_class_indices"] == (0, 2)
    assert len(result.diagnostics["dice_after"]) == 2
