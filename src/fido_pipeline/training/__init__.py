"""Training-only datasets, targets, models, losses, and runners."""

from .augmentation import (
    FundusAugmentationConfiguration, FundusSegmentationAugmentation,
    OCTAugmentationConfiguration, OCTSegmentationAugmentation, apply_projection_mode,
)
from .annotations import RawMicroscopeAnnotation, RawMicroscopeAnnotationReader
from .datasets import (
    FundusSegmentationDataset, InMemoryNativeFundusDataset,
    MONAIFundusPatchDataset,
    InMemoryNativeOCTProjectionDataset,
    InMemoryOCTProjectionDataset, OCTSegmentationDataset,
)
from .losses import MultilabelSegmentationLoss
from .tool_consistency import ToolObjectConsistencyPostprocessor
from .segmentation_inference import SegmentationInferenceEngine, SegmentationPrediction
from .augmentation_analysis import TrainingAugmentationAnalyzer
from .inference import OCTSegmentationInferenceEngine, OCTSegmentationInferenceResult
from .monitoring import TrainingRunMonitor
from .run_analysis import FundusTrainingRunAnalyzer
from .run_comparison import FundusTrainingRunComparator
from .oct_run_analysis import OCTTrainingRunAnalyzer
from .sampling import presence_balanced_sampler
from .splits import grouped_scenario_split, grouped_scenario_train_validation_test_split
from .targets import OCTTarget, OCTTargetGenerator, OCTTargetStore
from .trainer import SegmentationTrainer, TrainerConfiguration
from .visualization import OCTTargetVisualizer

__all__ = [
    "FundusSegmentationDataset", "InMemoryNativeFundusDataset",
    "MONAIFundusPatchDataset",
    "FundusAugmentationConfiguration", "FundusSegmentationAugmentation",
    "InMemoryNativeOCTProjectionDataset",
    "InMemoryOCTProjectionDataset", "MultilabelSegmentationLoss",
    "ToolObjectConsistencyPostprocessor",
    "SegmentationInferenceEngine", "SegmentationPrediction",
    "TrainingAugmentationAnalyzer",
    "OCTAugmentationConfiguration", "OCTSegmentationAugmentation", "apply_projection_mode",
    "RawMicroscopeAnnotation", "RawMicroscopeAnnotationReader",
    "OCTSegmentationDataset", "OCTTargetVisualizer",
    "OCTTarget", "OCTTargetGenerator", "OCTTargetStore", "SegmentationTrainer",
    "TrainerConfiguration", "TrainingRunMonitor", "FundusTrainingRunAnalyzer",
    "FundusTrainingRunComparator",
    "presence_balanced_sampler",
    "OCTTrainingRunAnalyzer",
    "OCTSegmentationInferenceEngine",
    "OCTSegmentationInferenceResult", "grouped_scenario_split",
    "grouped_scenario_train_validation_test_split",
]
