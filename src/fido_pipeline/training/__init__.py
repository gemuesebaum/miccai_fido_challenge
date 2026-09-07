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
from .tip_crop_dataset import (
    CATEGORY_EMPTY, CATEGORY_SHAFT, CATEGORY_TIP, TipCropDataset, TipCropEvaluationDataset,
    rectangle_distance_to_point,
)
from .tip_detection_crops import (
    CATEGORY_BACKGROUND as TIP_DETECTION_CATEGORY_BACKGROUND,
    CATEGORY_ENDOILLUMINATOR as TIP_DETECTION_CATEGORY_ENDOILLUMINATOR,
    CATEGORY_SHAFT as TIP_DETECTION_CATEGORY_SHAFT,
    CATEGORY_TIP as TIP_DETECTION_CATEGORY_TIP,
    TipDetectionCropDataset, TipDetectionCropEvaluationDataset, sliding_window_heatmap,
)
from .tool_consistency import ToolConsistencyDiagnostics, ToolObjectConsistencyPostprocessor
from .segmentation_inference import SegmentationInferenceEngine, SegmentationPrediction
from .augmentation_analysis import TrainingAugmentationAnalyzer
from .class_frequency_analysis import ClassFrequencyAnalyzer, load_frequency_rows
from .inference import OCTSegmentationInferenceEngine, OCTSegmentationInferenceResult
from .monitoring import TrainingRunMonitor
from .run_analysis import FundusTrainingRunAnalyzer
from .run_comparison import FundusTrainingRunComparator
from .ensemble_evaluation import FundusEnsembleEvaluator
from .oct_run_analysis import OCTTrainingRunAnalyzer
from .model_registry_analysis import SegmentationModelRegistryAnalyzer
from .specialist_pair_analysis import SpecialistTrainingPairAnalyzer
from .oct_run_comparison import OCTTrainingRunComparator
from .oct_mask_inspection import (
    OCTMaskInspectionResult, OCTMaskInspectionVisualizer, OCTTestMaskInspector,
)
from .oct_class_inspection import (
    OCTClassInspection, OCTClassInspector, OCTClassVisualizer,
)
from .oct_semantic_mapping import (
    OCTSemanticMappingConfiguration, OCTSemanticMappingEstimator,
)
from .oct_native_semantics import (
    HomographyFilteredComponentExtractor, HomographyFilteredILMExtractor,
    Label7DonutILMExtractor, NativeOCTSemanticMapper,
    OCTSemanticComparisonVisualizer, OCTSemanticTarget,
)
from .fundus_visible_vessels import (
    FundusVisibleVesselInspection, FundusVisibleVesselInspector,
    FundusVisibleVesselVisualizer,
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
    "FundusSegmentationDataset", "InMemoryNativeFundusDataset",
    "MONAIFundusPatchDataset", "MONAIOCTAugmentedDataset", "TargetSubsetDataset",
    "TipZoomCropd",
    "FundusAugmentationConfiguration", "FundusSegmentationAugmentation",
    "SharedGeometricAugmentationConfiguration", "SHARED_GEOMETRY",
    "InMemoryNativeOCTProjectionDataset",
    "InMemoryOCTProjectionDataset", "MultilabelSegmentationLoss",
    "ExclusiveClassSegmentationLoss",
    "ToolConsistencyDiagnostics",
    "ToolObjectConsistencyPostprocessor",
    "SegmentationInferenceEngine", "SegmentationPrediction",
    "TrainingAugmentationAnalyzer",
    "ClassFrequencyAnalyzer", "load_frequency_rows",
    "OCTAugmentationConfiguration", "OCTSegmentationAugmentation", "apply_projection_mode",
    "RawMicroscopeAnnotation", "RawMicroscopeAnnotationReader",
    "OCTSegmentationDataset", "OCTTargetVisualizer",
    "OCTTarget", "OCTTargetGenerator", "OCTTargetStore", "SegmentationTrainer",
    "TrainerConfiguration", "TrainingRunMonitor", "FundusTrainingRunAnalyzer",
    "FundusTrainingRunComparator", "FundusEnsembleEvaluator",
    "presence_balanced_sampler",
    "OCTTrainingRunAnalyzer", "OCTTrainingRunComparator",
    "SegmentationModelRegistryAnalyzer",
    "SpecialistTrainingPairAnalyzer",
    "OCTMaskInspectionResult", "OCTMaskInspectionVisualizer", "OCTTestMaskInspector",
    "OCTClassInspection", "OCTClassInspector", "OCTClassVisualizer",
    "OCTSemanticMappingConfiguration", "OCTSemanticMappingEstimator",
    "NativeOCTSemanticMapper", "OCTSemanticComparisonVisualizer", "OCTSemanticTarget",
    "Label7DonutILMExtractor",
    "HomographyFilteredILMExtractor", "HomographyFilteredComponentExtractor",
    "FundusVisibleVesselInspection", "FundusVisibleVesselInspector",
    "FundusVisibleVesselVisualizer",
    "SemanticMaskCache", "SemanticMaskCacheData",
    "OCTSegmentationInferenceEngine",
    "OCTSegmentationInferenceResult", "grouped_scenario_split",
    "fraction_train_validation_split",
    "grouped_scenario_train_validation_test_split",
    "hybrid_scenario_train_validation_test_split",
    "HeatmapPresenceLoss", "SegmentationAuxiliaryLoss", "ToolKeypointDataset", "load_tool_keypoint_records",
    "TipCropRefinementLoss", "TipCropDataset", "TipCropEvaluationDataset",
    "TipDetectionCropDataset", "TipDetectionCropEvaluationDataset", "sliding_window_heatmap",
    "TIP_DETECTION_CATEGORY_TIP",
    "TIP_DETECTION_CATEGORY_SHAFT", "TIP_DETECTION_CATEGORY_ENDOILLUMINATOR", "TIP_DETECTION_CATEGORY_BACKGROUND",
    "CATEGORY_TIP", "CATEGORY_EMPTY", "CATEGORY_SHAFT", "rectangle_distance_to_point",
    "render_gaussian_heatmap", "build_target", "CHANNEL_NAMES",
]
