"""Write the README figures to docs/figures.

Uses the cached results of the demo notebooks (notebooks/demo/cache); frames that are not
cached yet are segmented and registered on the CPU with the single-model pipeline.

    .venv/bin/python scripts/make_readme_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from fido_pipeline import demo_data as du  # noqa: E402
from fido_pipeline.visualization import CorrespondenceVisualizer  # noqa: E402
from fido_pipeline.visualization.demo import (  # noqa: E402
    BenchmarkReport,
    OCTVolumeVisualizer,
    PipelineDiagram,
    RegistrationVisualizer,
    SegmentationComparison,
    SequenceVideo,
)

FIGURES = du.ROOT / "docs/figures"
MATCHES = dict(count=50, selection="random", color_by="uniform", uniform_color="yellow", point_size=8,
               show_selection_in_title=False, display=False)


def main() -> None:
    showcase = du.Frame("Scenario_03", "00010")
    OCTVolumeVisualizer(showcase.oct_volume).show(
        projection=showcase.enface, fundus=showcase.fundus, display=False,
        save_path=FIGURES / "modalities.jpg")
    RegistrationVisualizer(showcase).show_ground_truth(display=False, save_path=FIGURES / "task_ground_truth.jpg")

    benchmark = BenchmarkReport()
    RegistrationVisualizer(showcase).show_corner_error(
        benchmark.prediction(showcase), display=False, save_path=FIGURES / "score_corner_error.jpg")
    benchmark.show_success_curve(display=False, save_path=FIGURES / "score_success_curve.jpg")

    frame = du.Frame("Scenario_03", "00012")   # a split-0 validation frame
    direct = du.direct_roma_matches(frame)
    CorrespondenceVisualizer(frame.fundus, frame.enface, direct).show(
        **MATCHES, fixed_title="color fundus image", moving_title="OCT en-face",
        save_path=FIGURES / "direct_roma_matching.jpg")

    SegmentationComparison(frame, frame.segmentation()).show_prediction(
        display=False, save_path=FIGURES / "segmentation.jpg")

    run = frame.registration()
    CorrespondenceVisualizer(run.rendered.fixed, run.rendered.moving).show(
        run.filtered_matches, **MATCHES, fixed_region=run.crop_box,
        fixed_title="fundus segmentation (crop around the tool tip)", moving_title="OCT segmentation (mirrored)",
        save_path=FIGURES / "mask_matching.jpg")

    PipelineDiagram().show(display=False, save_path=FIGURES / "pipeline_overview.png")

    report = BenchmarkReport().for_scenario("Scenario_10")
    SequenceVideo(du.sequence("Scenario_10"), report.homographies, report.errors, report.branches).show_frames(
        [report.median_index, report.worst_index], ["median frame", "worst frame"], display=False,
        save_path=FIGURES / "pred_vs_gt_median_and_worst.jpg")
    print("figures written to", FIGURES.relative_to(du.ROOT))


if __name__ == "__main__":
    main()
