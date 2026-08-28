import matplotlib
import numpy as np

matplotlib.use("Agg")

from fido_pipeline.segmentation import RepresentationResult
from fido_pipeline.visualization import SegmentationVisualizer


def test_segmentation_visualizer_views() -> None:
    raw = np.zeros((16, 16, 3), dtype=np.uint8)
    result = RepresentationResult(
        image=np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16),
        kind="vessel_probability",
        runtime_ms=1.0,
    )
    visualizer = SegmentationVisualizer(raw, result)
    assert len(visualizer.show(view="mask", threshold=0.4, display=False).axes) == 1
    assert len(visualizer.show(view="overlay", display=False).axes) == 1
    assert len(visualizer.show(view="side_by_side", display=False).axes) == 3
