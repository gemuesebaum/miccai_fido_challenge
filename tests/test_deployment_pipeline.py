import numpy as np

from fido_pipeline.deployment import (
    FidoRegistrationPipeline, FundusPreprocessor, MaskPrediction,
    MeanProbabilityMerger, PipelineIntegrationVisualizer,
    ProbabilityPredictor, SemanticMaskProvider,
)
from fido_pipeline.mask_registration.models import MaskRegistrationResult


class ConstantPredictor(ProbabilityPredictor):
    def __init__(self, value): self.value = value
    def predict_probability(self, image):
        return np.full((2, *image.shape[-2:]), self.value, np.float32)


class FixedProvider:
    def __init__(self, prediction): self.prediction = prediction
    def provide(self, source): return self.prediction


class FixedRegistration:
    def __init__(self, homography): self.homography = homography
    def register(self, pair):
        return MaskRegistrationResult(
            homography=self.homography, success=True, method="fixed", runtime_ms=1,
            processed_pair=pair, correspondences=None,
            filtered_correspondences=None, initial=None, candidates=[], diagnostics={},
        )


def test_ensemble_merges_before_thresholding():
    provider = SemanticMaskProvider(
        preprocessor=FundusPreprocessor(),
        predictors=(ConstantPredictor(.2), ConstantPredictor(.8)),
        class_names=("vessels", "tool"), output_shape=(8, 8), thresholds=.49,
        merger=MeanProbabilityMerger(),
    )
    result = provider.provide(np.zeros((8, 8, 3), np.uint8))
    np.testing.assert_allclose(result.probability, .5)
    assert result.mask.all()
    assert result.diagnostics["ensemble_size"] == 2


def test_outer_pipeline_composes_coordinate_frames():
    probability = np.ones((1, 8, 8), np.float32)
    fixed = MaskPrediction(
        probability, probability > 0, ("vessels",),
        np.diag((.5, .5, 1)), 1,
    )
    moving = MaskPrediction(
        probability, probability > 0, ("vessels",),
        np.array([[-4, 0, 4], [0, 4, 4], [0, 0, 1]], float), 1,
    )
    mask_homography = np.array([[2, 0, 3], [0, 2, 5], [0, 0, 1]], float)
    pipeline = FidoRegistrationPipeline(
        fundus_mask_provider=FixedProvider(fixed),
        oct_mask_provider=FixedProvider(moving),
        registration_pipeline=FixedRegistration(mask_homography),
    )
    result = pipeline.predict(np.zeros((2, 2, 2)), np.zeros((16, 16, 3)))
    expected = np.linalg.inv(fixed.source_to_mask) @ mask_homography @ moving.source_to_mask
    expected /= expected[2, 2]
    np.testing.assert_allclose(result.homography, expected)
    assert result.success


def test_outer_pipeline_returns_valid_fallback():
    class BrokenProvider:
        def provide(self, source): raise RuntimeError("broken")
    pipeline = FidoRegistrationPipeline(
        fundus_mask_provider=BrokenProvider(), oct_mask_provider=BrokenProvider(),
        registration_pipeline=FixedRegistration(np.eye(3)),
    )
    result = pipeline.predict(np.zeros((2, 2, 2)), np.zeros((4, 4, 3)))
    np.testing.assert_array_equal(result.homography, np.eye(3))
    assert not result.success
    assert "failure_reason" in result.diagnostics


def test_correspondence_visualizer_accepts_different_mask_shapes():
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots()
    PipelineIntegrationVisualizer._show_correspondences(
        axis,
        np.zeros((1024, 1024), np.float32),
        np.zeros((512, 512), np.float32),
        None,
        100,
    )
    assert axis.images[0].get_array().shape == (1024, 1536)
    plt.close(figure)
