import numpy as np
import pytest

from fido_pipeline.training import (
    ExclusiveClassSegmentationLoss,
    FundusSegmentationAugmentation, InMemoryNativeFundusDataset,
    InMemoryNativeOCTProjectionDataset, InMemoryOCTProjectionDataset,
    MultilabelSegmentationLoss, OCTTarget,
    OCTAugmentationConfiguration, OCTSegmentationAugmentation,
    OCTTargetGenerator, OCTTargetStore, RawMicroscopeAnnotationReader,
    OCTSegmentationInferenceEngine, TrainingRunMonitor, apply_projection_mode,
    SegmentationTrainer, TrainerConfiguration, presence_balanced_sampler,
    TipZoomCropd,
    ToolConsistencyDiagnostics,
    ToolObjectConsistencyPostprocessor,
    SegmentationInferenceEngine,
    TrainingAugmentationAnalyzer, TargetSubsetDataset,
    SpecialistTrainingPairAnalyzer,
    grouped_scenario_split, grouped_scenario_train_validation_test_split,
    hybrid_scenario_train_validation_test_split,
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
    for class_name, filename in reader.CLASS_FILES:
        mask = np.zeros((12, 14), dtype=np.uint8)
        if class_name == "vessels":
            mask[2:5, 2:7] = 255
        elif class_name == "ilm":
            mask.fill(255); mask[3:5, 3:5] = 0
        Image.fromarray(mask).save(directory / filename)
    assert reader.available(reference)
    annotation = reader.load(reference)
    assert annotation.case_id == reference.case_id
    assert annotation.class_names[0] == "vessels"
    assert annotation.probability.shape == (5, 12, 14)
    assert annotation.probability[1].sum() == 4
    assert annotation.inverted_source_classes == ("ilm",)
    assert annotation.convention_flags == ()


def test_raw_annotation_reader_handles_already_correct_ilm_convention(tmp_path):
    from fido_pipeline.data import FidoDataset
    from PIL import Image

    build_case(tmp_path)
    reference = FidoDataset(tmp_path).references[0]
    directory = reference.microscope_path.parent / "Segmentation"
    directory.mkdir()
    reader = RawMicroscopeAnnotationReader()
    for class_name, filename in reader.CLASS_FILES:
        # If ILM unexpectedly changes to conventional white foreground, the
        # configured inversion makes it enormous and this check must stop us.
        mask = np.zeros((12, 14), dtype=np.uint8)
        if class_name == "vessels": mask[1:3, 1:4] = 255
        if class_name == "ilm": mask[5:7, 5:7] = 255
        Image.fromarray(mask).save(directory / filename)
    with pytest.warns(RuntimeWarning, match="already_white_foreground"):
        annotation = reader.load(reference)
    assert annotation.probability[1].sum() == 4
    assert annotation.inverted_source_classes == ()
    assert annotation.convention_flags


def test_in_memory_native_fundus_dataset_uses_exact_masks(tmp_path):
    from fido_pipeline.data import FidoDataset
    from PIL import Image

    build_case(tmp_path)
    reference = FidoDataset(tmp_path).references[0]
    directory = reference.microscope_path.parent / "Segmentation"
    directory.mkdir()
    reader = RawMicroscopeAnnotationReader()
    for class_name, filename in reader.CLASS_FILES:
        mask = np.zeros((12, 14), dtype=np.uint8)
        if class_name == "vessels": mask[2:5, 3:8] = 255
        if class_name == "ilm": mask.fill(255); mask[4:6, 5:8] = 0
        Image.fromarray(mask).save(directory / filename)
    dataset = InMemoryNativeFundusDataset(tmp_path, cache_shape=(12, 14))
    sample = dataset[0]
    assert dataset.class_names == reader.class_names
    assert sample["input"].shape == (3, 12, 14)
    assert sample["target"].shape == (5, 12, 14)
    assert sample["target"][0].sum() == 15
    assert sample["target"][1].sum() == 6
    assert set(np.unique(sample["target"])) == {0., 1.}
    assert dataset.cache_bytes > 0


def test_grouped_split_never_mixes_validation_scenario():
    case_ids = ["Scenario_01_00000", "Scenario_01_00001", "Scenario_02_00000"]
    train, valid = grouped_scenario_split(case_ids, validation_scenarios=("Scenario_02",))
    assert train == [0, 1]
    assert valid == [2]


def test_grouped_three_way_split_keeps_test_held_out():
    case_ids = ["Scenario_01_00000", "Scenario_02_00000", "Scenario_03_00000"]
    train, valid, test = grouped_scenario_train_validation_test_split(
        case_ids, validation_scenarios=("Scenario_02",), test_scenarios=("Scenario_03",),
    )
    assert train == [0]
    assert valid == [1]
    assert test == [2]


def test_hybrid_split_samples_validation_from_every_development_scenario():
    case_ids = [
        *(f"Scenario_01_{index:05d}" for index in range(10)),
        *(f"Scenario_02_{index:05d}" for index in range(10)),
        *(f"Scenario_10_{index:05d}" for index in range(4)),
    ]
    train, valid, test = hybrid_scenario_train_validation_test_split(
        case_ids, test_scenarios=("Scenario_10",), validation_fraction=.2, seed=4,
    )
    assert len(train) == 16
    assert len(valid) == 4
    assert test == list(range(20, 24))
    assert {case_ids[index].rsplit("_", 1)[0] for index in valid} == {
        "Scenario_01", "Scenario_02",
    }


def test_specialist_explicit_case_ids_may_cross_stored_splits():
    analyzer = object.__new__(SpecialistTrainingPairAnalyzer)
    analyzer.vessel_metadata = {
        "training_case_ids": ["Scenario_01_00001"],
        "validation_case_ids": ["Scenario_02_00001"],
        "test_case_ids": ["Scenario_10_00001"],
    }
    selected = analyzer._select_cases(
        "test", 1, ["Scenario_01_00001", "Scenario_02_00001"], 0,
    )
    assert selected == ("Scenario_01_00001", "Scenario_02_00001")
    sampled = analyzer._select_cases("all", 3, None, 0)
    assert set(sampled) == {
        "Scenario_01_00001", "Scenario_02_00001", "Scenario_10_00001",
    }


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


def test_topk_loss_and_deep_supervision_backpropagate_all_outputs():
    torch = pytest.importorskip("torch")
    outputs = tuple(
        torch.zeros((2, 2, 8, 8), requires_grad=True) for _ in range(3)
    )
    target = torch.zeros_like(outputs[0]); target[:, 0, 2:6, 2:6] = 1
    loss, metrics = MultilabelSegmentationLoss(
        class_weights=(2, 1), vessel_cldice_weight=0,
        topk_fraction=.1, deep_supervision_weights=(1, .5, .25),
    )(outputs, target)
    assert set(metrics) >= {"topk_bce", "deep_supervision_loss", "primary_loss"}
    loss.backward()
    assert all(output.grad is not None for output in outputs)


def test_presence_balanced_sampler_prefers_rare_positive_cases():
    class Dataset:
        targets = (
            np.array([[[1]], [[0]]], np.float32),
            np.array([[[1]], [[0]]], np.float32),
            np.array([[[1]], [[1]]], np.float32),
        )

        def __getitem__(self, index):
            return {"target": self.targets[index]}

    sampler = presence_balanced_sampler(Dataset(), range(3), maximum_weight=5, seed=4)
    assert sampler.weights[2] > sampler.weights[0]
    assert len(list(sampler)) == 3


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


def test_native_oct_projection_dataset_uses_volume_labels(tmp_path):
    from PIL import Image

    build_case(tmp_path, depth=4, size=6)
    volume_dir = (
        tmp_path / "Task 2" / "scenario_a" / "iOCT Microscope" / "Volume" / "00001"
    )
    segmentation_dir = volume_dir / "Segmentation"
    segmentation_dir.mkdir()
    for index in range(4):
        labels = np.zeros((6, 6), dtype=np.uint8)
        labels[1:3, index:index + 2] = 3
        if index == 2:
            labels[4, 4] = 12
        Image.fromarray(labels).save(segmentation_dir / f"{index:05d}.png")

    dataset = InMemoryNativeOCTProjectionDataset(tmp_path)
    sample = dataset[0]
    assert dataset.label_ids == (3, 12)
    assert dataset.class_names == ("label_3", "label_12")
    assert dataset.projection_names == ("full_std", "full_mean", "p10_shadow")
    assert sample["input"].shape == (3, 4, 6)
    assert sample["target"].shape == (2, 4, 6)
    assert sample["target"][0].sum() == 8
    assert sample["target"][1].sum() == 1
    assert sample["valid"].all()
    assert dataset.cache_bytes > 0


def test_projection_input_modes_repeat_the_requested_channel():
    torch = pytest.importorskip("torch")
    image = torch.stack(tuple(torch.full((3, 4), value) for value in (1., 2., 3.)))[None]
    assert torch.equal(apply_projection_mode(image, "all"), image)
    for mode, value in (("std_repeated", 1), ("mean_repeated", 2), ("p10_repeated", 3)):
        result = apply_projection_mode(image, mode)
        assert result.shape == image.shape
        assert torch.all(result == value)


def test_target_subset_preserves_oct_input_metadata(tmp_path):
    build_case(tmp_path, depth=3, size=6)
    segmentation_dir = (
        tmp_path / "Task 2" / "scenario_a" / "iOCT Microscope" /
        "Volume" / "00001" / "Segmentation"
    )
    segmentation_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for index in range(3):
        labels = np.zeros((6, 6), dtype=np.uint8)
        labels[1:3, 1:3] = 3
        labels[2:4, 4:6] = 12
        Image.fromarray(labels).save(segmentation_dir / f"{index:05d}.png")

    source = InMemoryNativeOCTProjectionDataset(tmp_path)
    subset = TargetSubsetDataset(source, ("label_3",))
    assert subset.projection_names == source.projection_names
    assert subset.label_ids == source.label_ids
    assert subset.class_names == ("label_3",)
    assert subset[0]["target"].shape[0] == 1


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


def test_fundus_augmentation_preserves_joint_contract():
    torch = pytest.importorskip("torch")
    image = torch.rand(2, 3, 32, 40)
    target = torch.rand(2, 5, 32, 40)
    valid = torch.ones(2, 1, 32, 40)
    output, warped_target, warped_valid = FundusSegmentationAugmentation()(
        image, target, valid,
    )
    assert output.shape == (2, 3, 512, 512)
    assert warped_target.shape == (2, 5, 512, 512)
    assert warped_valid.shape == (2, 1, 512, 512)


def test_cpu_oct_inference_returns_named_native_probabilities():
    torch = pytest.importorskip("torch")
    from fido_pipeline.data import FidoCase, VolumeGeometry

    model = torch.nn.Conv2d(3, 5, 1)
    case = FidoCase(
        "case", np.random.default_rng(2).integers(0, 255, (8, 12, 16), dtype=np.uint8),
        np.zeros((20, 24, 3), dtype=np.uint8),
        geometry=VolumeGeometry(axis_order=("slow_scan", "axial", "fast_scan")),
    )
    result = OCTSegmentationInferenceEngine(
        model=model, device="cpu", output_shape=(32, 40)
    ).predict(case)
    assert result.probability.shape == (5, 32, 40)
    assert result.native_probability.shape == (5, 8, 16)
    assert result.class_names[0] == "vessels"
    assert result.device == "cpu"


def test_training_monitor_writes_portable_jsonl(tmp_path):
    monitor = TrainingRunMonitor(tmp_path, {"dataset_cases": 3})
    monitor.log_epoch({"epoch": 1, "validation": {"loss": .4}})
    monitor.finish(status="complete", epochs=1, best_score=.7)
    run = __import__("json").loads((tmp_path / "run.json").read_text())
    assert run["status"] == "complete"
    assert run["best_selection_score"] == .7
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 1


def test_structured_tool_losses_are_finite_and_backpropagate():
    torch = pytest.importorskip("torch")
    logits = torch.randn(2, 5, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 2, 2:7, 2:7] = 1
    target[:, 3, 10:14, 10:14] = 1
    loss, metrics = MultilabelSegmentationLoss(
        class_weights=(3, .25, 1, .5, .5), vessel_cldice_weight=.1,
        tool_indices=(2, 3, 4), topk_bce_mix=0,
    )(logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert set(metrics) >= {
        "tool_identity_loss", "tool_object_identity_loss",
        "tool_union_dice_loss", "tool_union_bce_loss", "tool_separation_loss",
    }


def test_structured_tool_union_loss_is_safe_under_autocast():
    torch = pytest.importorskip("torch")
    logits = torch.randn(1, 4, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 1, 2:12, 3:7] = 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = MultilabelSegmentationLoss(
            class_weights=(.25, 1., 1., 1.), vessel_cldice_weight=0.,
            tool_indices=(1, 2, 3), tool_union_bce_weight=.2,
            tool_object_identity_weight=.1,
        )(logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["tool_union_bce_loss"])


def test_tool_object_consistency_assigns_one_identity_per_component():
    probability = np.zeros((5, 12, 12), np.float32)
    probability[2, 2:8, 2:5] = .9
    probability[3, 2:8, 5:8] = .8
    result = ToolObjectConsistencyPostprocessor(
        (2, 3, 4), minimum_component_pixels=1,
    )(probability)
    active_tool_classes = (result[2:5].reshape(3, -1).max(axis=1) > 0).sum()
    assert active_tool_classes == 1


def test_tool_object_consistency_dilation_links_fragments_without_growing_mask():
    probability = np.zeros((5, 24, 24), np.float32)
    probability[2, 8:12, 3:7] = .9
    probability[3, 8:12, 12:16] = .8
    original_union = probability[2:5].max(axis=0) >= .5
    result = ToolObjectConsistencyPostprocessor(
        (2, 3, 4), minimum_component_pixels=1,
        discovery_dilation_radius_px=3,
    )(probability)
    result_union = result[2:5].max(axis=0) >= .5
    assert np.array_equal(result_union, original_union)
    assert result[2, original_union].min() >= .5
    assert not result[3].any()


def _two_cannula_components():
    probability = np.zeros((5, 40, 40), np.float32)
    probability[4, 2:10, 2:10] = .9  # 64 px, class 4 -> local tool index 2
    probability[4, 30:33, 30:33] = .9  # 9 px, far enough apart to stay separate
    return probability


def test_keep_largest_component_drops_smaller_same_class_objects():
    probability = _two_cannula_components()
    postprocessor = ToolObjectConsistencyPostprocessor(
        (2, 3, 4), minimum_component_pixels=1, discovery_dilation_radius_px=2,
    )
    result, diagnostics = postprocessor(
        probability, object_consistency=True, keep_largest_component=True,
        return_diagnostics=True,
    )
    assert isinstance(diagnostics, ToolConsistencyDiagnostics)
    assert result[4, 2:10, 2:10].min() > 0
    assert result[4, 30:33, 30:33].max() == 0
    assert diagnostics.kept_mask[2, 5, 5]
    assert diagnostics.discarded_mask[2, 31, 31]
    assert not diagnostics.discarded_mask[2, 5, 5]


def test_keep_largest_component_without_object_consistency_uses_plain_components():
    probability = _two_cannula_components()
    postprocessor = ToolObjectConsistencyPostprocessor(
        (2, 3, 4), minimum_component_pixels=1, discovery_dilation_radius_px=2,
    )
    result = postprocessor(probability, object_consistency=False, keep_largest_component=True)
    assert result[4, 2:10, 2:10].min() > 0
    assert result[4, 30:33, 30:33].max() == 0


def test_keep_largest_component_off_matches_prior_default_behavior():
    probability = _two_cannula_components()
    postprocessor = ToolObjectConsistencyPostprocessor(
        (2, 3, 4), minimum_component_pixels=1, discovery_dilation_radius_px=2,
    )
    result = postprocessor(probability, object_consistency=True, keep_largest_component=False)
    assert result[4, 2:10, 2:10].min() > 0
    assert result[4, 30:33, 30:33].min() > 0
    bare = postprocessor(probability)
    assert isinstance(bare, np.ndarray)
    assert np.array_equal(bare, result)


def test_shared_inference_exposes_raw_tta_and_object_consistent_outputs():
    torch = pytest.importorskip("torch")
    model = torch.nn.Conv2d(3, 5, 1)
    with torch.no_grad():
        model.weight.zero_(); model.bias.fill_(-8)
        model.bias[2] = 3; model.bias[3] = 2
    engine = SegmentationInferenceEngine(
        model, device="cpu", tta="flip4", exclusive_class_indices=(2, 3, 4),
        minimum_component_pixels=1,
    )
    result = engine.predict(np.zeros((3, 12, 12), np.float32))
    assert result.raw_probability.shape == (5, 12, 12)
    assert result.tta == "flip4"
    assert result.object_consistency
    assert result.mask[2].all()
    assert not result.mask[3].any()


def test_vessel_only_elastic_never_deforms_tool_patches():
    torch = pytest.importorskip("torch")
    from fido_pipeline.training.datasets import VesselOnlyElasticd
    sample = {
        "input": torch.rand(3, 32, 32),
        "target": torch.zeros(5, 32, 32),
        "valid": torch.ones(1, 32, 32),
    }
    sample["target"][2, 10:20, 10:20] = 1
    transform = VesselOnlyElasticd(probability=1., magnitude_range=(8., 8.))
    result = transform(sample)
    assert torch.equal(result["input"], sample["input"])
    assert torch.equal(result["target"], sample["target"])


def test_augmentation_analyzer_case_selection_is_reproducible():
    analyzer = object.__new__(TrainingAugmentationAnalyzer)
    analyzer.seed = 17
    analyzer.case_ids = tuple(f"case_{index}" for index in range(10))
    first = analyzer.selected_case_ids(4)
    second = analyzer.selected_case_ids(4)
    assert first == second
    assert analyzer.selected_case_ids(indices=(2, 7)) == ("case_2", "case_7")
    assert analyzer.selected_case_ids(case_ids=("case_4",)) == ("case_4",)


def test_high_resolution_convnext_produces_native_logits_and_auxiliaries():
    torch = pytest.importorskip("torch")
    from fido_pipeline.training.models import FundusHighResolutionConvNeXtUNet
    model = FundusHighResolutionConvNeXtUNet(5, pretrained=False)
    source = torch.rand(1, 3, 128, 128)
    model.train()
    outputs = model(source)
    assert len(outputs) == 5
    assert all(output.shape == (1, 5, 128, 128) for output in outputs)
    model.eval()
    assert model(source).shape == (1, 5, 128, 128)


@pytest.mark.parametrize("kwargs", [
    {"backbone": "small"},
    {"global_context": True},
    {"stem": "soft"},
    {"backbone": "small", "global_context": True, "stem": "soft"},
])
def test_high_resolution_convnext_resolution_screen_variants_run(kwargs):
    torch = pytest.importorskip("torch")
    from fido_pipeline.training.models import FundusHighResolutionConvNeXtUNet
    model = FundusHighResolutionConvNeXtUNet(3, pretrained=False, **kwargs)
    source = torch.rand(1, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        output = model(source)
    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()


def test_exclusive_class_loss_tip_weight_is_a_noop_by_default():
    torch = pytest.importorskip("torch")
    logits = torch.randn(1, 3, 20, 20)
    target = torch.zeros(1, 3, 20, 20)
    target[0, 0, 2:18, 9:11] = 1.
    loss = ExclusiveClassSegmentationLoss(class_weights=(1., 1., 1.))
    _, metrics = loss(logits, target)
    assert metrics["tool_object_tip_loss"].item() == 0.
    assert metrics["tool_cldice_loss"].item() == 0.
    assert metrics["tool_boundary_loss"].item() == 0.


def test_exclusive_class_loss_tip_weight_emphasizes_tip_region():
    torch = pytest.importorskip("torch")
    logits = torch.randn(1, 3, 20, 20, requires_grad=True)
    target = torch.zeros(1, 3, 20, 20)
    target[0, 0, 2:18, 9:11] = 1.
    loss = ExclusiveClassSegmentationLoss(
        class_weights=(1., 1., 1.), tool_indices=(0, 1, 2), tool_object_tip_weight=0.5,
    )
    total, metrics = loss(logits, target)
    assert metrics["tool_object_tip_loss"].item() != 0.
    total.backward()
    assert torch.isfinite(logits.grad).all()


def test_exclusive_class_loss_tool_topology_terms_are_finite_and_backprop():
    torch = pytest.importorskip("torch")
    logits = torch.randn(1, 3, 20, 20, requires_grad=True)
    target = torch.zeros(1, 3, 20, 20)
    target[0, 0, 2:18, 9:11] = 1.
    loss = ExclusiveClassSegmentationLoss(
        class_weights=(1., 1., 1.), tool_indices=(0, 1, 2),
        tool_cldice_weight=0.2, tool_boundary_weight=0.1,
    )
    total, metrics = loss(logits, target)
    assert torch.isfinite(metrics["tool_cldice_loss"])
    assert torch.isfinite(metrics["tool_boundary_loss"])
    total.backward()
    assert torch.isfinite(logits.grad).all()


def test_tip_zoom_cropd_is_noop_at_zero_probability():
    torch = pytest.importorskip("torch")
    target = torch.zeros(3, 64, 64)
    target[0, 5:60, 30:32] = 1.
    data = {
        "input": torch.rand(3, 64, 64), "target": target, "valid": torch.ones(1, 64, 64),
    }
    transform = TipZoomCropd(keys=("input", "target", "valid"), tool_indices=(0, 1, 2), probability=0.)
    result = transform(data)
    assert torch.equal(result["target"], data["target"])


def test_tip_zoom_cropd_zooms_in_on_tip_region():
    torch = pytest.importorskip("torch")
    target = torch.zeros(3, 128, 128)
    target[0, 10:118, 60:64] = 1.
    data = {
        "input": torch.rand(3, 128, 128), "target": target, "valid": torch.ones(1, 128, 128),
    }
    transform = TipZoomCropd(
        keys=("input", "target", "valid"), tool_indices=(0, 1, 2),
        probability=1., crop_size=64,
    )
    result = transform(data)
    assert result["target"].shape == target.shape
    assert result["input"].shape == data["input"].shape
    # Zooming into a sub-window and upsampling back must not shrink the
    # object's footprint relative to the original full-frame extent.
    assert result["target"][0].sum() >= target[0].sum()
