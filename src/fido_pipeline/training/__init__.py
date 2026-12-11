"""Training-only datasets, targets, models, losses, and runners."""

from .augmentation import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    OCTAugmentationConfiguration, OCTSegmentationAugmentation,
    SharedGeometricAugmentationConfiguration, SHARED_GEOMETRY,
    apply_projection_mode,
)
from .annotations import RawMicroscopeAnnotation, RawMicroscopeAnnotationReader
from .datasets import (
    FundusSegmentationDataset, InMemoryNativeFundusDataset,
    MONAIFundusPatchDataset, MONAIOCTAugmentedDataset, TargetSubsetDataset,
    InMemoryNativeOCTProjectionDataset, TipZoomCropd,
    InMemoryOCTProjectionDataset, OCTSegmentationDataset,
)
from .losses import (
    ExclusiveClassSegmentationLoss, HeatmapPresenceLoss, MultilabelSegmentationLoss,
    SegmentationAuxiliaryLoss, TipCropRefinementLoss,
)
from .tool_consistency import ToolConsistencyDiagnostics, ToolObjectConsistencyPostprocessor
from .segmentation_inference import SegmentationInferenceEngine, SegmentationPrediction
from .monitoring import TrainingRunMonitor
from .oct_class_inspection import (
    OCTClassInspection, OCTClassInspector, OCTClassVisualizer,
)
from .oct_native_semantics import (
    HomographyFilteredComponentExtractor, HomographyFilteredILMExtractor,
    Label7DonutILMExtractor, NativeOCTSemanticMapper,
    OCTSemanticComparisonVisualizer, OCTSemanticTarget,
)
from .semantic_mask_cache import SemanticMaskCache, SemanticMaskCacheData
from .sampling import presence_balanced_sampler
from .splits import (
    fraction_train_validation_split, grouped_scenario_split,
    grouped_scenario_train_validation_test_split,
    hybrid_scenario_train_validation_test_split,
)
from .targets import OCTTarget, OCTTargetGenerator, OCTTargetStore
from .tool_keypoints import (
    CHANNEL_NAMES, ToolKeypointDataset, build_target,
    load_tool_keypoint_records, render_gaussian_heatmap,
)
from .trainer import SegmentationTrainer, TrainerConfiguration
from .visualization import OCTTargetVisualizer

__all__ = [
    "FundusSegmentationDataset",
    "InMemoryNativeFundusDataset",
    "MONAIFundusPatchDataset",
    "MONAIOCTAugmentedDataset",
    "TargetSubsetDataset",
    "TipZoomCropd",
    "FundusAugmentationConfiguration",
    "FundusSegmentationAugmentation",
    "SharedGeometricAugmentationConfiguration",
    "SHARED_GEOMETRY",
    "InMemoryNativeOCTProjectionDataset",
    "InMemoryOCTProjectionDataset",
    "MultilabelSegmentationLoss",
    "ExclusiveClassSegmentationLoss",
    "ToolConsistencyDiagnostics",
    "ToolObjectConsistencyPostprocessor",
    "SegmentationInferenceEngine",
    "SegmentationPrediction",
    "OCTAugmentationConfiguration",
    "OCTSegmentationAugmentation",
    "apply_projection_mode",
    "RawMicroscopeAnnotation",
    "RawMicroscopeAnnotationReader",
    "OCTSegmentationDataset",
    "OCTTargetVisualizer",
    "OCTTarget",
    "OCTTargetGenerator",
    "OCTTargetStore",
    "SegmentationTrainer",
    "TrainerConfiguration",
    "TrainingRunMonitor",
    "presence_balanced_sampler",
    "OCTClassInspection",
    "OCTClassInspector",
    "OCTClassVisualizer",
    "NativeOCTSemanticMapper",
    "OCTSemanticComparisonVisualizer",
    "OCTSemanticTarget",
    "Label7DonutILMExtractor",
    "HomographyFilteredILMExtractor",
    "HomographyFilteredComponentExtractor",
    "SemanticMaskCache",
    "SemanticMaskCacheData",
    "grouped_scenario_split",
    "fraction_train_validation_split",
    "grouped_scenario_train_validation_test_split",
    "hybrid_scenario_train_validation_test_split",
    "HeatmapPresenceLoss",
    "SegmentationAuxiliaryLoss",
    "ToolKeypointDataset",
    "load_tool_keypoint_records",
    "TipCropRefinementLoss",
    "render_gaussian_heatmap",
    "build_target",
    "CHANNEL_NAMES",
]
