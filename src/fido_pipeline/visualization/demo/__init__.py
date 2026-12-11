"""Visualizers of the demo notebooks.

Each class takes its data once in the constructor; every display choice is a keyword of
its ``show*`` methods, which also accept ``save_path`` and ``display``. Data loading lives
in ``fido_pipeline.demo_data``.
"""

from ._base import ImagePanels
from .data import AnnotationVisualizer, OCTVolumeVisualizer, ProjectionVisualizer, ScenarioOverview
from .evaluation import BenchmarkReport
from .pipeline import PipelineDiagram
from .registration import MatchingInputVisualizer, RegistrationVisualizer, VesselOverlapVisualizer
from .segmentation import ArchitectureDiagram, SegmentationComparison, ValidationDiceVisualizer
from .video import SequenceVideo

__all__ = [
    "AnnotationVisualizer",
    "ArchitectureDiagram",
    "BenchmarkReport",
    "ImagePanels",
    "MatchingInputVisualizer",
    "OCTVolumeVisualizer",
    "PipelineDiagram",
    "ProjectionVisualizer",
    "RegistrationVisualizer",
    "ScenarioOverview",
    "SegmentationComparison",
    "SequenceVideo",
    "ValidationDiceVisualizer",
    "VesselOverlapVisualizer",
]
