import numpy as np

from fido_pipeline.deployment import (
    CompositeMaskProvider, FidoRegistrationPipeline, FundusPreprocessor, MaskPrediction,
    MeanProbabilityMerger, PipelineIntegrationVisualizer,
    OCTProjectionPreprocessor, ProbabilityPredictor, SemanticMaskProvider,
    TorchSegmentationPredictor,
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
        self.pair = pair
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


def test_composite_provider_merges_disjoint_specialist_channels():
    transform = np.eye(3)
    vessels = np.zeros((3, 4, 4), np.float32); vessels[0] = .8
    tools = np.zeros((3, 4, 4), np.float32); tools[2] = .9
    provider = CompositeMaskProvider((
        FixedProvider(MaskPrediction(
            vessels, vessels >= .5, ("vessels", "ilm", "forceps"), transform, 1,
        )),
        FixedProvider(MaskPrediction(
            tools, tools >= .5, ("vessels", "ilm", "forceps"), transform, 1,
        )),
    ))
    result = provider.provide(np.zeros((4, 4, 3), np.uint8))
    assert result.mask[0].all()
    assert result.mask[2].all()
    assert not result.mask[1].any()
    assert result.diagnostics["specialist_count"] == 2


def test_oct_predictor_resizes_to_recorded_training_input_shape():
    import torch

    class ShapeRecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.seen_shape = None

        def forward(self, value):
            self.seen_shape = tuple(value.shape[-2:])
            return value[:, :1] + self.anchor

    model = ShapeRecordingModel()
    predictor = TorchSegmentationPredictor(
        model, device="cpu", roi_size=(512, 512), input_shape=(512, 512),
    )
    probability = predictor.predict_probability(np.zeros((3, 128, 512), np.float32))
    assert model.seen_shape == (512, 512)
    assert probability.shape == (1, 512, 512)


def test_oct_projection_preprocessor_flips_every_channel_horizontally_by_default():
    from fido_pipeline.enface import ProjectionSpec

    volume = np.zeros((2, 3, 4), np.float32)
    volume[:, :, 0] = 1
    plain, _ = OCTProjectionPreprocessor(
        (ProjectionSpec("mean", "mean"),), flip_horizontal=False,
    ).prepare(volume)
    flipped, diagnostics = OCTProjectionPreprocessor(
        (ProjectionSpec("mean", "mean"),),
    ).prepare(volume)
    np.testing.assert_array_equal(flipped, np.flip(plain, axis=2))
    assert diagnostics["orientation_operations"] == ("flip_horizontal",)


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


def test_registration_consumes_displayed_masks_not_overlapping_raw_probabilities():
    probability = np.zeros((3, 8, 8), np.float32)
    probability[1, 2:6, 2:6] = .9
    probability[2, 2:6, 2:6] = .7
    mask = np.zeros_like(probability, dtype=bool)
    mask[1, 2:6, 2:6] = True
    prediction = MaskPrediction(
        probability, mask, ("vessels", "endoilluminator", "cannula"), np.eye(3), 1,
    )
    registration = FixedRegistration(np.eye(3))
    pipeline = FidoRegistrationPipeline(
        fundus_mask_provider=FixedProvider(prediction),
        oct_mask_provider=FixedProvider(prediction),
        registration_pipeline=registration,
    )
    pipeline.predict(np.zeros((2, 2, 2)), np.zeros((8, 8, 3)))
    assert registration.pair.fixed[1].sum() == 16
    assert registration.pair.fixed[2].sum() == 0
    assert registration.pair.metadata["registration_mask_source"] == "thresholded_object_consistent_masks"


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
