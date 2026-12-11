"""Videos of a whole sequence: the ground truth alone, or prediction and ground truth side by side."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from fido_pipeline import demo_data as du

from ._base import finish, image_axes

CYAN, YELLOW, WHITE = (0, 230, 230), (255, 220, 0), (255, 255, 255)
BRANCH_BGR = {"tool_guided_vessel": (70, 140, 230), "tool_only": (255, 160, 40)}


class SequenceVideo:
    """Renders the frames of a sequence with the en-face mapped into the full fundus image.

    Without predictions only the ground truth can be rendered; with predictions (and their
    errors and branches) each frame shows ground truth and prediction side by side, above a
    strip of the per-frame error.
    """

    def __init__(self, frames: Sequence[du.Frame], predictions: Sequence[np.ndarray] | None = None,
                 errors: Sequence[float] | None = None, branches: Sequence[str] | None = None,
                 *, limit: float = 20.0) -> None:
        self.frames = list(frames)
        self.predictions = None if predictions is None else list(predictions)
        self.errors = None if errors is None else np.asarray(errors, dtype=float)
        self.branches = None if branches is None else list(branches)
        self.limit = limit

    # ------------------------------------------------------------------ outputs

    def write_ground_truth(self, stem: str, *, size: int = 720, fps: int = 8, gif_width: int = 720) -> None:
        images = [self._mapping(frame, frame.ground_truth, size, frame.name, [(frame.ground_truth, CYAN, False)])
                  for frame in self.frames]
        self._write(images, stem, fps, gif_width)

    def write_comparison(self, stem: str, *, panel: int = 540, fps: int = 6, gif_width: int = 800,
                         error_strip: bool = True) -> None:
        images = [self.comparison_image(index, panel=panel, error_strip=error_strip) for index in range(len(self.frames))]
        self._write(images, stem, fps, gif_width)

    def show_frames(self, indices: Sequence[int], labels: Sequence[str], *, panel: int = 540,
                    figure_width: float = 13, save_path=None, display: bool = True):
        """Still images of single comparison frames, one per row."""
        figure, axes = image_axes(len(indices), 1, (figure_width, figure_width * 0.54))
        for ax, index, label in zip(axes[:, 0], indices, labels):
            ax.imshow(self.comparison_image(index, panel=panel, error_strip=False, label=label))
        return finish(figure, save_path, display)

    def comparison_image(self, index: int, *, panel: int = 540, error_strip: bool = True,
                         label: str | None = None) -> np.ndarray:
        if self.predictions is None:
            raise ValueError("predictions are needed for a comparison")
        frame, H_gt, H_pred = self.frames[index], self.frames[index].ground_truth, self.predictions[index]
        error = frame.error(H_pred) if self.errors is None else self.errors[index]
        branch = "" if self.branches is None else f"   ({self.branches[index].replace('_', ' ')})"
        title = f"{label}: " if label else ""
        title += f"{frame.name}   corner error {error:.1f} px{branch}"

        left = self._mapping(frame, H_gt, panel, "ground truth", [(H_gt, CYAN, False)])
        right = self._mapping(frame, H_pred, panel, "prediction", [(H_gt, CYAN, True), (H_pred, YELLOW, False)])
        row = np.hstack([left, np.zeros((panel, 8, 3), np.uint8), right])
        header = np.zeros((30, row.shape[1], 3), dtype=np.uint8)
        if error > self.limit:   # failed frames get a red header
            header[:, :, 0] = 150
        cv2.putText(header, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        parts = [header, row]
        if error_strip and self.errors is not None:
            parts.append(self._error_strip(row.shape[1], index))
        return np.vstack(parts)

    # ------------------------------------------------------------------ drawing

    @staticmethod
    def _mapping(frame: du.Frame, H, size: int, title: str, outlines) -> np.ndarray:
        image = du.warp_enface(frame.fundus, frame.enface, H)
        image = (cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
        for H_outline, colour, dashed in outlines:
            _polygon(image, du.project(H_outline, du.FULL_FIELD) * size / du.FUNDUS_SIZE, colour, dashed)
        cv2.rectangle(image, (0, 0), (size, 26), (0, 0, 0), -1)
        cv2.putText(image, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return image

    def _error_strip(self, width: int, current: int, height: int = 64) -> np.ndarray:
        strip = np.full((height, width, 3), 20, dtype=np.uint8)
        step = width / len(self.errors)
        level = lambda e: height - 6 - int((height - 12) * np.clip(np.log10(max(e, 1)) / np.log10(300), 0, 1))
        for i, error in enumerate(self.errors):
            colour = BRANCH_BGR.get(self.branches[i], (150, 150, 150)) if self.branches else (150, 150, 150)
            cv2.rectangle(strip, (int(i * step + 1), level(error)), (int((i + 1) * step - 1), height - 6), colour, -1)
        limit = level(self.limit)
        for x in range(0, width, 8):
            cv2.line(strip, (x, limit), (x + 4, limit), (230, 230, 230), 1)
        cv2.rectangle(strip, (int(current * step), 2), (int((current + 1) * step), height - 4), WHITE, 2)
        cv2.putText(strip, f"{self.limit:.0f} px", (4, limit - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1,
                    cv2.LINE_AA)
        return strip

    @staticmethod
    def _write(images, stem: str, fps: int, gif_width: int, gif_colors: int = 64) -> None:
        """An MP4 at full size (for slides) and a smaller animated GIF (renders on GitHub)."""
        import imageio.v2 as imageio

        du.MEDIA.mkdir(exist_ok=True)
        gif, mp4 = du.MEDIA / f"{stem}.gif", du.MEDIA / f"{stem}.mp4"
        height = round(images[0].shape[0] * gif_width / images[0].shape[1])
        frames = [Image.fromarray(image).resize((gif_width, height), Image.Resampling.LANCZOS)
                  .quantize(colors=gif_colors, method=Image.Quantize.MEDIANCUT) for image in images]
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
        with imageio.get_writer(mp4, fps=fps, codec="libx264", quality=7, macro_block_size=2,
                                pixelformat="yuv420p") as writer:
            for image in images:
                writer.append_data(image)
        for path in (gif, mp4):
            print(f"{path.relative_to(du.ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")


def _polygon(image, corners, colour, dashed=False, thickness=2) -> None:
    points = corners.round().astype(np.int32)
    if not dashed:
        cv2.polylines(image, [points], True, colour, thickness, cv2.LINE_AA)
        return
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        for t in np.arange(0, 1, 0.08):
            p = (a + (b - a) * t).astype(int)
            q = (a + (b - a) * min(t + 0.045, 1)).astype(int)
            cv2.line(image, tuple(p), tuple(q), colour, thickness, cv2.LINE_AA)
