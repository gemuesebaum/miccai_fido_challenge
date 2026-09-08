"""V2 registration pipeline -- see ``recipe.py``'s own module docstring for
the overview of what changed from v1 and why."""

from .branches import GenericFallbackBranch, ToolOnlyBranchV2
from .preprocessing import (
    ABSOLUTE_FLOOR_PX, DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT, RELATIVE_FRACTION, TOOL_CLASSES,
    EndoilluminatorRemovalProcessor, PerClassBilateralPresenceProcessor, UnifiedObjectConsistencyProcessor,
    class_presence_thresholds,
)
from .recipe import (
    CLASS_NAMES, PipelineRecipeV2, V2RegistrationPipeline, build_registration_pipeline_v2,
)
from .tool_only import (
    CannulaKeypointRayToolOnlyStrategy, RomaSimilarityToolOnlyStrategy,
    ToolOnlyDispatchPipeline, ToolOnlyRegistrationStrategy,
)

__all__ = [
    "GenericFallbackBranch", "ToolOnlyBranchV2",
    "ABSOLUTE_FLOOR_PX", "DEFAULT_MEDIAN_PIXELS_WHEN_PRESENT", "RELATIVE_FRACTION", "TOOL_CLASSES",
    "EndoilluminatorRemovalProcessor", "PerClassBilateralPresenceProcessor", "UnifiedObjectConsistencyProcessor",
    "class_presence_thresholds",
    "CLASS_NAMES", "PipelineRecipeV2", "V2RegistrationPipeline", "build_registration_pipeline_v2",
    "CannulaKeypointRayToolOnlyStrategy", "RomaSimilarityToolOnlyStrategy",
    "ToolOnlyDispatchPipeline", "ToolOnlyRegistrationStrategy",
]
