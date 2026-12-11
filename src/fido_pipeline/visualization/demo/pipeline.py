"""Overview diagram of the pipeline: shared segmentation, a decision tree and its two main routes."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ._base import finish

COMMON, VESSEL_ROUTE, TOOL_ROUTE, OTHER = "#d9ead3", "#cfe2f3", "#fde9c4", "#eeeeee"


class PipelineDiagram:
    """Inputs → segmentation → decision tree → one of three routes → homography."""

    VESSEL_STEPS = ("crop 512 × 512 around the tool tip",
                    "match: RoMa v2 on the colour-rendered\nmasks, best of 4 rotations",
                    "filter: keep matches whose two points\nlie on the same class, most confident 69%",
                    "fit: MAGSAC homography (8 DoF)",
                    "refine: class-aware Dice\non the whole OCT field")
    TOOL_STEPS = ("crop 256 × 256 around the tool tip",
                  "match: RoMa v2 on the\ninstrument masks",
                  "filter: keep matches whose two points\nboth lie on the instrument",
                  "fit: similarity transform (4 DoF)\nrotation, scale, shift",
                  None)
    OTHER_CASES = ("several instruments in view", "vessels, but no usable instrument",
                   "instrument + ILM", "instrument classes disagree", "nothing usable: fallback")

    def show(self, *, figure_size: tuple[float, float] = (16, 11), save_path=None, display: bool = True):
        figure, ax = plt.subplots(figsize=figure_size)
        ax.set_xlim(0, 16)
        ax.set_ylim(-0.55, 11)
        ax.axis("off")
        self.ax = ax

        self._box(4.6, 10.3, 4.4, 0.8, "color fundus image\n1024 × 1024 RGB", "white")
        self._box(11.4, 10.3, 4.4, 0.8, "iOCT volume 128 × 512 × 512\n→ en-face projections", "white")
        self._box(8, 8.9, 10.8, 0.9, "segmentation: four ConvNeXt U-Nets, both images\n"
                  "masks of vessels · ILM · forceps · endoilluminator · cannula", COMMON)
        self._arrow((4.6, 9.88), (4.6, 9.37))
        self._arrow((11.4, 9.88), (11.4, 9.37))
        self._box(8, 7.65, 6.4, 0.75, "decision tree: what do the masks of both images show?", "white", bold=True)
        self._arrow((8, 8.43), (8, 8.05))

        columns = {"vessels": (2.9, VESSEL_ROUTE, "vessels in both + a shared instrument"),
                   "tool": (8.0, TOOL_ROUTE, "no vessels + one matched instrument"),
                   "other": (13.2, OTHER, "other cases")}
        for route, (x, colour, title) in columns.items():
            self._arrow((8 + (x - 8) * 0.35, 7.26), (x, 6.62))
            self._box(x, 6.2, 4.7 if route != "other" else 4.3, 0.8, title, colour, bold=True)

        step_y = (5.05, 4.05, 3.05, 2.05, 1.05)
        for x, steps in ((2.9, self.VESSEL_STEPS), (8.0, self.TOOL_STEPS)):
            previous = 5.78
            for y, text in zip(step_y, steps):
                self._arrow((x, previous), (x, y + 0.4))
                if text is None:
                    self._box(x, y, 4.3, 0.72, "no refinement: nothing left to compare", "white", muted=True)
                else:
                    self._box(x, y, 4.3, 0.72, text, "white")
                previous = y - 0.38
        self._box(13.2, 3.55, 3.9, 3.7, "\n".join(f"· {case}" for case in self.OTHER_CASES)
                  + "\n\neach with its own choice\nof classes, crop and fit", "white", align="left")
        self._arrow((13.2, 5.78), (13.2, 5.42))

        self._box(8, -0.05, 7.2, 0.62, "homography: normalized OCT → fundus pixels", COMMON, bold=True)
        for x, start in ((2.9, 0.67), (8.0, 0.67), (13.2, 1.68)):
            self._arrow((x, start), (8 + (x - 8) * 0.4, 0.28))
        ax.set_title("Pipeline overview", fontsize=15, fontweight="bold")
        return finish(figure, save_path, display)

    def _box(self, x, y, width, height, text, colour, *, bold=False, align="center", muted=False):
        self.ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.05",
                                         facecolor=colour, edgecolor="gray" if muted else "black", linewidth=1.2,
                                         linestyle="--" if muted else "-"))
        left = align == "left"
        self.ax.text(x - width / 2 + 0.25 if left else x, y, text, ha="left" if left else "center", va="center",
                     fontsize=10.5, fontweight="bold" if bold else "normal", linespacing=1.5,
                     color="gray" if muted else "black", style="italic" if muted else "normal")

    def _arrow(self, start, end):
        self.ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color="black",
                                          linewidth=1.5))
