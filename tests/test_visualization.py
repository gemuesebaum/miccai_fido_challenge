import matplotlib
import numpy as np

matplotlib.use("Agg")

from fido_pipeline.data import FidoCase, VolumeGeometry
from fido_pipeline.enface import EnfaceOrienter, EnfaceResampler, EnfaceResult
from fido_pipeline.matching import MatchResult
from fido_pipeline.visualization import CorrespondenceVisualizer, EnfaceVisualizer, checkerboard, draw_matches, overlay_images, plot_image_grid


def test_comparison_images() -> None:
    fixed = np.zeros((20, 30), dtype=np.float32)
    moving = np.ones((10, 15), dtype=np.float32)
    assert overlay_images(fixed, moving).shape == (20, 30, 3)
    assert checkerboard(fixed, moving).shape == (20, 30, 3)


def test_figures() -> None:
    image = np.zeros((10, 12), dtype=np.float32)
    figure = plot_image_grid([image, image], ["a", "b"], columns=2)
    assert len(figure.axes) == 2
    matches = draw_matches(image, image, np.array([[1, 2]], dtype=float), np.array([[3, 4]], dtype=float))
    assert len(matches.axes) == 1


def test_enface_visualizer_understands_fido_axes() -> None:
    case = FidoCase(
        "case",
        np.zeros((4, 6, 8), dtype=np.uint8),
        np.zeros((12, 12, 3), dtype=np.uint8),
        geometry=VolumeGeometry(axis_order=("slow_scan", "axial", "fast_scan")),
    )
    figure = EnfaceVisualizer().bscans(case, [0, 3], columns=2)
    assert len(figure.axes) == 2


def test_correspondence_visualizer_quality_threshold_and_fps() -> None:
    matches = MatchResult(
        points_fixed=np.array([[0, 0], [9, 0], [0, 9], [9, 9]], np.float32),
        points_moving=np.array([[1, 1], [8, 1], [1, 8], [8, 8]], np.float32),
        confidence=np.array([0.1, 0.9, 0.7, 0.8], np.float32),
        method="test",
        runtime_ms=1.0,
    )
    visualizer = CorrespondenceVisualizer(np.zeros((10, 10)), np.zeros((10, 10)), matches)
    selected = visualizer.select_indices(
        count=2, selection="quality", confidence_threshold=0.75
    )
    np.testing.assert_array_equal(selected, [1, 3])
    assert len(visualizer.select_indices(count=3, selection="fps")) == 3
    figure = visualizer.show(count=2, show_lines=False, color_by="confidence", display=False)
    assert len(figure.axes) == 3  # two images plus confidence colorbar


def test_square_enface_resampling_records_coordinate_scale() -> None:
    source = EnfaceResult(
        image=np.zeros((128, 512), np.float32),
        method="mean",
        source_shape=(128, 512, 512),
        transform_to_volume=np.eye(3),
        runtime_ms=1.0,
    )
    result = EnfaceResampler((512, 512)).resample(source)
    assert result.image.shape == (512, 512)
    np.testing.assert_allclose(result.transform_to_volume, np.diag([1.0, 0.25, 1.0]))


def test_enface_orientation_flip_then_counter_clockwise_rotation() -> None:
    source = EnfaceResult(
        image=np.arange(6, dtype=np.float32).reshape(2, 3),
        method="mean",
        source_shape=(2, 4, 3),
        transform_to_volume=np.eye(3),
        runtime_ms=1.0,
    )
    result = EnfaceOrienter(
        flip_vertical=True, rotate_quarter_turns=1
    ).orient(source)
    np.testing.assert_array_equal(result.image, np.rot90(np.flipud(source.image)))
    assert result.image.shape == (3, 2)
    # Oriented top-left maps back to source bottom-right.
    np.testing.assert_allclose(result.transform_to_volume @ [0, 0, 1], [2, 1, 1])
