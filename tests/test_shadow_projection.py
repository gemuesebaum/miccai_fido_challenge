import matplotlib
import numpy as np

matplotlib.use("Agg")

from fido_pipeline.data import FidoCase, VolumeGeometry
from fido_pipeline.enface import ShadowProjectionBank
from fido_pipeline.visualization import ShadowProjectionVisualizer


def test_shadow_bank_and_blind_visualizer() -> None:
    case = FidoCase(
        "case",
        np.random.default_rng(2).integers(0, 256, (8, 32, 16), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.uint8),
        geometry=VolumeGeometry(axis_order=("slow_scan", "axial", "fast_scan")),
    )
    results = ShadowProjectionBank().generate(case)
    assert len(results) == 7
    assert all(result.image.shape == (8, 16) for result in results)
    figure = ShadowProjectionVisualizer().show(results, columns=3)
    assert len(figure.axes) == 9
