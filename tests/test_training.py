import numpy as np
import pytest

from fido_pipeline.training import (
    InMemoryOCTProjectionDataset, MultilabelSegmentationLoss, OCTTarget,
    OCTAugmentationConfiguration, OCTSegmentationAugmentation,
    OCTTargetGenerator, OCTTargetStore, RawMicroscopeAnnotationReader,
    apply_projection_mode,
    grouped_scenario_split,
)
from test_fido_dataset import build_case


def test_oct_target_inverse_warp_recovers_native_mask():
    height, width = 8, 12
    probability = np.zeros((2, height, width), np.float32)
    probability[0, 2:6, 3:9] = 1
    pixel_to_normalized = np.array(
        [[-2 / width, 0, 1], [0, 2 / height, -1], [0, 0, 1]], float
    )
    # This GT makes native-pixel -> microscope-pixel the identity.
    ground_truth = np.linalg.inv(pixel_to_normalized)
    target = OCTTargetGenerator(horizontal_mirror=False).generate(
        case_id="Scenario_01_00000",
        microscope_probability=probability,
        normalized_oct_to_microscope=ground_truth,
        native_shape=(height, width),
        class_names=("vessels", "tool"),
    )
    np.testing.assert_allclose(target.native_to_microscope, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(target.probability, probability, atol=1e-6)
    assert target.valid.all()


def test_oct_target_horizontal_mirror_updates_mask_and_transform():
    height, width = 5, 7
    probability = np.zeros((1, height, width), np.float32)
    probability[0, 1, 1] = 1
    pixel_to_normalized = np.array(
        [[-2 / width, 0, 1], [0, 2 / height, -1], [0, 0, 1]], float
    )
    target = OCTTargetGenerator(horizontal_mirror=True).generate(
        case_id="case", microscope_probability=probability,
        normalized_oct_to_microscope=np.linalg.inv(pixel_to_normalized),
        native_shape=(height, width), class_names=("vessels",),
    )
    assert target.probability[0, 1, width - 2] == pytest.approx(1)
    np.testing.assert_allclose(
        target.native_to_microscope,
        np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], float), atol=1e-6,
    )


def test_oct_target_store_roundtrip(tmp_path):
    probability = np.zeros((1, 4, 5), np.float32)
    target = OCTTargetGenerator().generate(
        case_id="Scenario_01_00000", microscope_probability=probability,
        normalized_oct_to_microscope=np.linalg.inv(
            np.array([[-2 / 5, 0, 1], [0, 2 / 4, -1], [0, 0, 1]], float)
        ),
        native_shape=(4, 5), class_names=("vessels",),
    )
    store = OCTTargetStore(tmp_path)
    store.save(target)
    loaded = store.load(target.case_id)
    assert loaded.case_id == target.case_id
    assert loaded.class_names == target.class_names
    np.testing.assert_array_equal(loaded.probability, target.probability)


def test_raw_microscope_annotation_reader(tmp_path):
    from fido_pipeline.data import FidoDataset
    from PIL import Image

    build_case(tmp_path)
    reference = FidoDataset(tmp_path).references[0]
    directory = reference.microscope_path.parent / "Segmentation"
    directory.mkdir()
    reader = RawMicroscopeAnnotationReader()
    for index, (_, filename) in enumerate(reader.CLASS_FILES):
        Image.fromarray(np.full((12, 14), index * 20, dtype=np.uint8)).save(directory / filename)
    assert reader.available(reference)
    annotation = reader.load(reference)
    assert annotation.case_id == reference.case_id
    assert annotation.class_names[0] == "vessels"
    assert annotation.probability.shape == (5, 12, 14)


def test_grouped_split_never_mixes_validation_scenario():
    case_ids = ["Scenario_01_00000", "Scenario_01_00001", "Scenario_02_00000"]
    train, valid = grouped_scenario_split(case_ids, validation_scenarios=("Scenario_02",))
    assert train == [0, 1]
    assert valid == [2]


def test_fixed_and_learned_projection_shapes():
    torch = pytest.importorskip("torch")
    from fido_pipeline.training.models.oct import (
        FixedProjectionBank, LearnedUnidirectionalProjector,
    )
    volume = torch.rand(2, 1, 32, 8, 12)
    assert FixedProjectionBank()(volume).shape == (2, 3, 8, 12)
    assert LearnedUnidirectionalProjector(8)(volume).shape == (2, 8, 8, 12)


def test_multilabel_loss_honors_valid_mask():
    torch = pytest.importorskip("torch")
    logits = torch.zeros((1, 2, 8, 8), requires_grad=True)
    target = torch.zeros_like(logits)
    valid = torch.zeros((1, 1, 8, 8))
    valid[:, :, 2:6, 2:6] = 1
    loss, metrics = MultilabelSegmentationLoss(
        class_weights=(2, 1), vessel_cldice_weight=0,
    )(logits, target, valid)
    assert torch.isfinite(loss)
    assert set(metrics) >= {"loss", "bce", "dice_loss"}
    loss.backward()


def test_in_memory_projection_dataset_caches_native_grid(tmp_path):
    build_case(tmp_path, depth=4, size=6)
    target_root = tmp_path / "targets"
    OCTTargetStore(target_root).save(OCTTarget(
        probability=np.zeros((5, 4, 6), dtype=np.float32),
        valid=np.ones((1, 4, 6), dtype=np.float32),
        native_to_microscope=np.eye(3), case_id="scenario_a_00001",
        class_names=("vessels", "ilm", "forceps", "endoilluminator", "cannula"),
    ))
    dataset = InMemoryOCTProjectionDataset(tmp_path, target_root)
    sample = dataset[0]
    assert dataset.projection_names == ("full_std", "full_mean", "p10_shadow")
    assert sample["input"].shape == (3, 4, 6)
    assert sample["target"].shape == (5, 4, 6)
    assert dataset.cache_bytes > 0


def test_projection_input_modes_repeat_the_requested_channel():
    torch = pytest.importorskip("torch")
    image = torch.stack(tuple(torch.full((3, 4), value) for value in (1., 2., 3.)))[None]
    assert torch.equal(apply_projection_mode(image, "all"), image)
    for mode, value in (("std_repeated", 1), ("mean_repeated", 2), ("p10_repeated", 3)):
        result = apply_projection_mode(image, mode)
        assert result.shape == image.shape
        assert torch.all(result == value)


def test_oct_augmentation_joint_output_contract():
    torch = pytest.importorskip("torch")
    configuration = OCTAugmentationConfiguration(
        output_shape=(32, 40), projection_mode_probabilities=(1, 0, 0, 0),
        horizontal_flip_probability=0, vertical_flip_probability=0,
        maximum_rotation_degrees=0, scale_range=(1, 1), maximum_translation_fraction=0,
        elastic_probability=0, brightness_range=(1, 1), contrast_range=(1, 1),
        gamma_range=(1, 1), noise_probability=0, blur_probability=0,
        stripe_probability=0,
    )
    image = torch.rand(2, 3, 8, 12)
    target = torch.rand(2, 5, 8, 12)
    valid = torch.ones(2, 1, 8, 12)
    output, warped_target, warped_valid = OCTSegmentationAugmentation(configuration)(
        image, target, valid
    )
    assert output.shape == (2, 3, 32, 40)
    assert warped_target.shape == (2, 5, 32, 40)
    assert warped_valid.shape == (2, 1, 32, 40)
    assert set(torch.unique(warped_valid).tolist()) <= {0., 1.}
