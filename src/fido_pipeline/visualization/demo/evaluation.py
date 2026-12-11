"""The stored v1 benchmark: tables and plots of the corner error over frames, branches and scenarios."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fido_pipeline import demo_data as du

from ._base import BRANCH_COLOURS, finish

BRANCHES = {
    "multi_tool_paired_vessel": "vessels in both; several tool objects, but one forceps/cannula pair matches",
    "multi_tool_paired": "as above, without vessels",
    "multi_tool_ambiguous_vessel": "vessels in both; tool objects that cannot be paired",
    "multi_tool_ambiguous": "as above, without vessels",
    "tool_guided_vessel": "vessels in both and one shared tool: crop on the tip, match, Dice refinement",
    "vessel_primary": "vessels in both, no usable tool: match the whole masks",
    "tool_ilm_guided": "no vessels; tool and ILM in both",
    "tool_only": "no vessels; one shared tool: tight crop, similarity fit",
    "generic_tool_fallback": "no vessels; one tool each, but the predicted classes disagree",
    "failure": "nothing usable: identity fallback",
}

# The two main routes of the pipeline overview; every other branch counts as "other cases".
ROUTES = {
    "vessels": ("tool_guided_vessel", "multi_tool_paired_vessel"),
    "tool": ("tool_only",),
}


class BenchmarkReport:
    """Corner errors of a stored benchmark run, by frame, branch and scenario."""

    def __init__(self, rows: dict[str, dict] | None = None, *, limit: float = 20.0) -> None:
        rows = du.load_benchmark() if rows is None else rows
        self.case_ids = sorted(rows)
        self.rows = [rows[case] for case in self.case_ids]
        self.errors = np.array([du.benchmark_error(row) for row in self.rows])
        self.branches = [row["adaptive_trace"]["branch"] for row in self.rows]
        self.scenarios = [row["scenario"] for row in self.rows]
        self.limit = limit

    # ------------------------------------------------------------------ selections

    def for_scenario(self, scenario: str) -> BenchmarkReport:
        return BenchmarkReport({case: row for case, row in zip(self.case_ids, self.rows)
                                if row["scenario"] == scenario}, limit=self.limit)

    @property
    def homographies(self) -> list[np.ndarray]:
        return [np.array(row["final_homography"]) for row in self.rows]

    def prediction(self, frame: du.Frame) -> np.ndarray:
        return self.homographies[self.case_ids.index(frame.case_id)]

    def error(self, frame: du.Frame) -> float:
        return float(self.errors[self.case_ids.index(frame.case_id)])

    @property
    def median_index(self) -> int:
        return int(np.argsort(self.errors)[len(self.errors) // 2])

    @property
    def worst_index(self) -> int:
        return int(np.argmax(self.errors))

    def route_statistics(self) -> dict[str, dict]:
        """Frames, share, AUC and failures of the two main routes and of all other cases."""
        assigned = {branch: route for route, branches in ROUTES.items() for branch in branches}
        statistics = {}
        for route in (*ROUTES, "other"):
            errors = self.errors[[assigned.get(branch, "other") == route for branch in self.branches]]
            statistics[route] = {"frames": len(errors), "share": len(errors) / len(self.errors),
                                 "auc": du.auc(errors) if len(errors) else float("nan"),
                                 "failures": int((errors > self.limit).sum())}
        return statistics

    # ------------------------------------------------------------------ tables

    def summary(self, *, branches: bool = False) -> None:
        print(f"{len(self.errors)} frames: AUC {du.auc(self.errors):.4f}, median corner error "
              f"{np.median(self.errors):.2f} px, {(self.errors > self.limit).sum()} frames above {self.limit:.0f} px")
        if branches:
            print("branches:", dict(Counter(self.branches)))

    def branch_table(self) -> None:
        print(f"{'branch':<30}{'frames':>7}{'AUC':>8}{'median px':>11}{'> 20 px':>9}   condition")
        for branch, condition in BRANCHES.items():
            errors = self._errors_where(np.array(self.branches) == branch)
            numbers = (f"{len(errors):>7}{du.auc(errors):>8.3f}{np.median(errors):>11.2f}"
                       f"{(errors > self.limit).sum():>9}") if len(errors) else f"{0:>7}{'':>28}"
            print(f"{branch:<30}{numbers}   {condition}")

    def scenario_table(self) -> None:
        print(f"{'scenario':<13}{'tool':<9}{'frames':>7}{'AUC':>8}{'median px':>11}{'> 20 px':>9}{'tool only':>11}")
        for scenario in sorted(set(self.scenarios)):
            selected = np.array(self.scenarios) == scenario
            print(f"{scenario:<13}{self._tool(scenario):<9}{self._row(selected)}")
        print(f"{'all':<22}{self._row(np.ones(len(self.errors), bool))}")

    def failure_breakdown(self) -> None:
        failed = self.errors > self.limit
        print(f"{failed.sum()} frames above {self.limit:.0f} px")
        print("by branch:", dict(Counter(b for b, f in zip(self.branches, failed) if f)))
        print("by tool:  ", dict(Counter(self._tool(s) for s, f in zip(self.scenarios, failed) if f)))

    def runtime_summary(self) -> None:
        runtime = np.array([row["case_wall_runtime_ms"] for row in self.rows]) / 1e3
        print(f"median {np.median(runtime):.1f} s, 95th percentile {np.percentile(runtime, 95):.1f} s, "
              f"max {runtime.max():.1f} s per frame")

    def frames_above(self, threshold: float) -> None:
        for case, error, branch in zip(self.case_ids, self.errors, self.branches):
            if error > threshold:
                print(f"{case}: {error:7.1f} px  ({branch})")

    def trace(self, index: int) -> None:
        trace = self.rows[index]["adaptive_trace"]
        print("branch:   ", trace["branch"])
        print("reason:   ", trace["reason"])
        print("vessel px:", trace["vessel_pixels"])
        print("tools:    ", trace["tools"]["fundus"], "(fundus) /", trace["tools"]["oct"], "(OCT)")

    # ------------------------------------------------------------------ plots

    def show_success_curve(self, *, max_threshold: int = 20, figure_size: tuple[float, float] = (8, 5),
                           title: str = "v1 success curve on the training data", save_path=None,
                           display: bool = True):
        thresholds = np.arange(max_threshold + 1)
        success = np.array([(self.errors <= t).mean() for t in thresholds])
        figure, ax = plt.subplots(figsize=figure_size)
        ax.fill_between(thresholds, success, alpha=0.25)
        ax.plot(thresholds, success, marker="o", linewidth=2)
        ax.set_xlim(0, max_threshold)
        ax.set_ylim(0, 1)
        ax.set_xlabel("corner error threshold (px)")
        ax.set_ylabel("fraction of frames within threshold")
        ax.set_title(f"{title}: AUC {du.auc(self.errors, max_threshold):.4f}")
        ax.grid(alpha=0.3)
        return finish(figure, save_path, display)

    def show_error_histograms(self, branches=("tool_guided_vessel", "tool_only"), *, clip: float = 60,
                              figure_size: tuple[float, float] = (14, 4.5), save_path=None, display: bool = True):
        figure, axes = plt.subplots(1, len(branches), figsize=figure_size, squeeze=False)
        for ax, branch in zip(axes[0], branches):
            errors = self._errors_where(np.array(self.branches) == branch)
            ax.hist(np.clip(errors, 0, clip), bins=np.arange(0, clip + 2, 2), color=BRANCH_COLOURS.get(branch, "gray"))
            ax.axvline(self.limit, color="black", linestyle="--", linewidth=1)
            ax.set_title(f"{branch.replace('_', ' ')}: {len(errors)} frames, "
                         f"{(errors > self.limit).mean():.0%} above {self.limit:.0f} px")
            ax.set_xlabel(f"corner error (px, clipped at {clip:.0f})")
            ax.set_ylabel("frames")
        figure.tight_layout()
        return finish(figure, save_path, display)

    def show_errors_per_frame(self, *, log_scale: bool = True, figure_size: tuple[float, float] = (14, 4.5),
                              title: str | None = None, save_path=None, display: bool = True):
        """One bar per frame, coloured by branch, with the 20 px limit dashed."""
        figure, ax = plt.subplots(figsize=figure_size)
        ax.bar(np.arange(len(self.errors)), self.errors, width=0.8,
               color=[BRANCH_COLOURS.get(branch, "tab:gray") for branch in self.branches])
        ax.axhline(self.limit, color="black", linestyle="--", linewidth=1)
        ax.text(len(self.errors) - 0.5, self.limit * 1.08, f"{self.limit:.0f} px: frames above score 0",
                ha="right", fontsize=9)
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlim(-1, len(self.errors))
        ax.set_xlabel("frame")
        ax.set_ylabel("corner error (px" + (", log scale)" if log_scale else ")"))
        ax.set_title(title or "corner error of the v1 prediction per frame")
        ax.legend(handles=[Line2D([], [], color=colour, linewidth=8, label=branch.replace("_", " "))
                           for branch, colour in BRANCH_COLOURS.items()], loc="upper left")
        ax.grid(axis="y", alpha=0.3, which="both")
        return finish(figure, save_path, display)

    # ------------------------------------------------------------------ helpers

    def _errors_where(self, selected) -> np.ndarray:
        return self.errors[np.asarray(selected, dtype=bool)]

    def _row(self, selected) -> str:
        errors = self._errors_where(selected)
        tool_only = sum(branch == "tool_only" for branch, s in zip(self.branches, selected) if s)
        return (f"{len(errors):>7}{du.auc(errors):>8.3f}{np.median(errors):>11.2f}"
                f"{(errors > self.limit).sum():>9}{tool_only:>11}")

    @staticmethod
    def _tool(scenario: str) -> str:
        return next(tool for tool in du.Frame(scenario, du.frame_ids(scenario)[0]).tools if tool != "endoilluminator")
