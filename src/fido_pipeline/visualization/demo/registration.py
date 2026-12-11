"""Figures of the registration: the OCT placed on the fundus image, the matcher's inputs, the refinement."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np

from fido_pipeline import demo_data as du

from ._base import GROUND_TRUTH_COLOUR, PREDICTION_COLOUR, closed, draw_field, finish, image_axes


class RegistrationVisualizer:
    """The en-face mapped into the full fundus image, one panel per frame.

    Every choice is a keyword of :meth:`show`; the frames are given once.
    """

    def __init__(self, frames: du.Frame | Sequence[du.Frame]) -> None:
        self.frames = [frames] if isinstance(frames, du.Frame) else list(frames)

    def show(self, homographies=None, *, titles: Sequence[str] | None = None, show_error: bool = True,
             show_prediction_outline: bool = True, show_ground_truth_outline: bool = True,
             legend: bool = True, panel_size: tuple[float, float] = (6.3, 6.8), save_path=None,
             display: bool = True):
        """``homographies``: one FIDO homography per frame; None maps every frame with its ground truth."""
        if homographies is None:
            homographies = [frame.ground_truth for frame in self.frames]
        elif isinstance(homographies, np.ndarray) and homographies.ndim == 2:
            homographies = [homographies]
        titles = list(titles) if titles is not None else [frame.name for frame in self.frames]
        figure, axes = image_axes(1, len(self.frames), panel_size)
        for ax, frame, H, title in zip(axes[0], self.frames, homographies, titles):
            ax.imshow(du.warp_enface(frame.fundus, frame.enface, H))
            if show_prediction_outline:
                draw_field(ax, H, colour=PREDICTION_COLOUR, label="prediction")
            if show_ground_truth_outline:
                draw_field(ax, frame.ground_truth, colour=GROUND_TRUTH_COLOUR, dashed=True, label="ground truth")
            ax.set_xlim(0, du.FUNDUS_SIZE)
            ax.set_ylim(du.FUNDUS_SIZE, 0)
            if legend and (show_prediction_outline or show_ground_truth_outline):
                ax.legend(loc="lower left")
            ax.set_title(f"{title}\ncorner error {frame.error(H):.1f} px" if show_error else title)
        return finish(figure, save_path, display)

    def show_ground_truth(self, *, field_colour: str = "white", panel_size: tuple[float, float] = (7, 7),
                          save_path=None, display: bool = True):
        """Left: the OCT scan field on the fundus image. Right: the en-face mapped in with the ground truth."""
        figure, axes = image_axes(len(self.frames), 2, panel_size)
        for frame, (left, right) in zip(self.frames, axes):
            left.imshow(frame.fundus)
            draw_field(left, frame.ground_truth, colour=field_colour)
            left.set_title("OCT scan field on the fundus image (ground truth)")
            right.imshow(du.warp_enface(frame.fundus, frame.enface, frame.ground_truth))
            right.set_title("en-face mapped into the fundus image with the ground truth")
        return finish(figure, save_path, display)

    def show_corner_error(self, homography, *, padding: int = 60, figure_size: tuple[float, float] = (7.5, 7.5),
                          save_path=None, display: bool = True):
        """The scored square of prediction and ground truth with the four corner distances (first frame)."""
        frame = self.frames[0]
        error, distances = du.corner_error(homography, frame.ground_truth)
        square_gt = du.project(frame.ground_truth, du.SCORED_SQUARE)
        square_predicted = du.project(homography, du.SCORED_SQUARE)
        figure, ax = plt.subplots(figsize=figure_size)
        ax.imshow(frame.fundus)
        ax.plot(*closed(square_gt).T, color=GROUND_TRUTH_COLOUR, linewidth=2, linestyle="--", label="ground truth")
        ax.plot(*closed(square_predicted).T, color=PREDICTION_COLOUR, linewidth=2, label="prediction")
        for (gx, gy), (px, py), distance in zip(square_gt, square_predicted, distances):
            ax.plot([gx, px], [gy, py], color="white", linewidth=1)
            ax.annotate(f"{distance:.1f} px", (px, py), color="white", fontsize=10, xytext=(6, 6),
                        textcoords="offset points")
        ax.set_xlim(square_gt[:, 0].min() - padding, square_gt[:, 0].max() + padding)
        ax.set_ylim(square_gt[:, 1].max() + padding, square_gt[:, 1].min() - padding)
        ax.legend(loc="lower left")
        ax.set_title(f"{frame.name}: corner error {error:.2f} px")
        ax.axis("off")
        return finish(figure, save_path, display)


class MatchingInputVisualizer:
    """What RoMa is given: the masks rendered as colour images, and the crop around the tool tip."""

    def __init__(self, run: du.RegistrationRun) -> None:
        self.run = run

    def show_rendering(self, *, panel_size: tuple[float, float] = (7, 7), save_path=None, display: bool = True):
        figure, axes = image_axes(1, 2, panel_size)
        axes[0, 0].imshow(self.run.rendered.fixed)
        axes[0, 0].set_title("fundus masks as the matcher sees them (1024 × 1024)")
        axes[0, 1].imshow(self.run.rendered.moving)
        axes[0, 1].set_title("OCT masks, mirrored (512 × 512)")
        return finish(figure, save_path, display)

    def show_crop(self, *, show_ground_truth_field: bool = True, panel_size: tuple[float, float] = (7, 7),
                  save_path=None, display: bool = True):
        if self.run.crop is None:
            raise ValueError(f"the {self.run.plan.branch} branch did not crop this frame")
        tip, entry = np.array(self.run.crop["tip_xy_full"]), np.array(self.run.crop["entry_xy_full"])
        x0, y0, x1, y1 = self.run.crop_box
        figure, axes = image_axes(1, 2, panel_size)
        left, right = axes[0]
        left.imshow(self.run.rendered.fixed)
        left.plot(*np.c_[entry, tip], color="white", linewidth=1.5, linestyle=":")
        left.scatter(*entry, s=90, color="lime", zorder=3, label="tool entry")
        left.scatter(*tip, s=90, color="white", zorder=3, label="tool tip")
        left.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=PREDICTION_COLOUR, linewidth=2))
        if show_ground_truth_field:
            draw_field(left, self.run.frame.ground_truth, colour=GROUND_TRUTH_COLOUR, dashed=True, linewidth=1.5,
                       label="OCT field (ground truth)")
        left.legend(loc="lower left")
        left.set_title(f"tip, entry and the {x1 - x0} × {y1 - y0} crop (yellow)")
        right.imshow(self.run.rendered.fixed[y0:y1, x0:x1])
        right.set_title("the crop that RoMa matches against the OCT masks")
        return finish(figure, save_path, display)


class VesselOverlapVisualizer:
    """Fundus vessels (green) and OCT vessels warped onto them (magenta), white where they overlap.

    One row per registration: the robust fit on the left, the refined homography on the right.
    """

    def __init__(self, runs: Sequence[du.RegistrationRun]) -> None:
        self.runs = list(runs)

    def show(self, *, margin: int = 40, panel_size: tuple[float, float] = (6.5, 6.6), save_path=None,
             display: bool = True):
        figure, axes = image_axes(len(self.runs), 2, panel_size)
        for run, row in zip(self.runs, axes):
            field = du.project(run.frame.ground_truth, du.FULL_FIELD)
            (fx0, fy0), (fx1, fy1) = field.min(0) - margin, field.max(0) + margin
            stages = ((run.registration.initial.homography, "MAGSAC fit"),
                      (run.registration.homography, "after Dice refinement"))
            for ax, (H_mask, label) in zip(row, stages):
                image, overlap = self._overlay(run, H_mask)
                ax.imshow(image)
                ax.set_xlim(fx0, fx1)
                ax.set_ylim(fy1, fy0)
                ax.set_title(f"{run.frame.name}, {label}\ncorner error {run.frame.error(run.to_fido(H_mask)):.1f} px, "
                             f"{overlap:.0%} of OCT vessel pixels on a fundus vessel")
        return finish(figure, save_path, display)

    @staticmethod
    def _overlay(run: du.RegistrationRun, H_mask):
        fundus_vessels = run.masks["fundus"].mask[0]
        oct_vessels = run.masks["oct"].mask[0].astype(np.float32)
        warped = cv2.warpPerspective(oct_vessels, H_mask, fundus_vessels.shape[::-1], flags=cv2.INTER_NEAREST) > 0.5
        image = np.zeros((*fundus_vessels.shape, 3), dtype=np.uint8)
        image[fundus_vessels] = (0, 200, 0)
        image[warped] = (230, 0, 230)
        image[fundus_vessels & warped] = (255, 255, 255)
        return image, (fundus_vessels & warped).sum() / warped.sum()
