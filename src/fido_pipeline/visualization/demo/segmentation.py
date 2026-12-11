"""Figures of the segmentation models: architecture, predictions against labels, validation Dice."""

from __future__ import annotations

import json
from collections.abc import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from fido_pipeline import demo_data as du

from ._base import CLASS_LABELS, class_legend, finish, image_axes


class ArchitectureDiagram:
    """The U-Net with ConvNeXt-Tiny encoder and high-resolution branch shared by all four models."""

    ENCODER, HIGH_RESOLUTION, DECODER = "#cfe2f3", "#fde9c4", "#d9ead3"
    LEVELS = ("1/1", "1/2", "1/4", "1/8", "1/16", "1/32")

    def show(self, *, show_instrument_heads: bool = True, figure_size: tuple[float, float] = (15, 7),
             save_path=None, display: bool = True):
        figure, ax = plt.subplots(figsize=figure_size)
        ax.set_xlim(-0.2, 13)
        ax.set_ylim(0.4, 6.9)
        ax.axis("off")
        self.ax, self.y = ax, {level: 6 - i for i, level in enumerate(self.LEVELS)}

        for level in self.LEVELS:
            ax.text(-0.1, self.y[level], level, ha="left", va="center", fontsize=10, color="gray")
        ax.text(3.2, 6.65, "encoder: ConvNeXt-Tiny (ImageNet)", ha="center", fontsize=11, fontweight="bold")
        ax.text(9.6, 6.65, "decoder", ha="center", fontsize=11, fontweight="bold")

        image = self._box(1.3, "1/1", "input image\n(3 channels)", "white", width=1.9)
        hr_full = self._box(4.3, "1/1", "conv × 2 · 24 ch", self.HIGH_RESOLUTION)
        hr_half = self._box(4.3, "1/2", "conv × 2 · 48 ch", self.HIGH_RESOLUTION)
        stages = [self._box(3.2, level, f"stage {i + 1} · {channels} ch", self.ENCODER)
                  for i, (level, channels) in enumerate(zip(self.LEVELS[2:], (96, 192, 384, 768)))]
        decoder = {level: self._box(9.6, level, f"up + fuse · {channels} ch", self.DECODER)
                   for level, channels in zip(self.LEVELS[:5], (32, 48, 96, 192, 384))}
        head = self._box(12.0, "1/1", "head:\nclass maps", "white", width=1.6)

        self._arrow((image[0], image[1] - 0.32), (stages[0][0] - 0.6, stages[0][1] + 0.32))
        self._arrow((image[0] + 0.97, image[1]), (hr_full[0] - 1.22, hr_full[1]))
        self._arrow((hr_full[0], hr_full[1] - 0.32), (hr_half[0], hr_half[1] + 0.32))
        for a, b in zip(stages, stages[1:]):
            self._arrow((a[0], a[1] - 0.32), (b[0], b[1] + 0.32))
        self._arrow((stages[-1][0] + 1.22, stages[-1][1]), (decoder["1/16"][0] - 0.6, decoder["1/16"][1] - 0.32))
        for low, high in zip(self.LEVELS[4:0:-1], self.LEVELS[3::-1]):
            self._arrow((decoder[low][0], decoder[low][1] + 0.32), (decoder[high][0], decoder[high][1] - 0.32))
        for start, level in [(stages[0], "1/4"), (stages[1], "1/8"), (stages[2], "1/16"),
                             (hr_half, "1/2"), (hr_full, "1/1")]:
            self._arrow((start[0] + 1.22, start[1]), (decoder[level][0] - 1.22, decoder[level][1]),
                        colour="gray", dashed=True)
        self._arrow((decoder["1/1"][0] + 1.22, decoder["1/1"][1]), (head[0] - 0.82, head[1]))
        ax.text(6.9, 3.15, "skip connections", color="gray", ha="center", fontsize=10, style="italic")
        ax.text(5.65, 5.5, "high-resolution branch", ha="left", va="center", fontsize=10, color="#b07a1a")
        if show_instrument_heads:
            ax.text(12.0, 4.85, "instrument models:\nextent head (any tool)\n+ identity head (which tool)",
                    ha="center", va="top", fontsize=9.5,
                    bbox=dict(boxstyle="round", facecolor="#f4cccc", edgecolor="gray"))
        ax.set_title("U-Net with a ConvNeXt-Tiny encoder (about 35 M parameters)", fontsize=13)
        return finish(figure, save_path, display)

    def _box(self, x, level, text, colour, width=2.4):
        y = self.y[level]
        self.ax.add_patch(FancyBboxPatch((x - width / 2, y - 0.3), width, 0.6, boxstyle="round,pad=0.04",
                                         facecolor=colour, edgecolor="black"))
        self.ax.text(x, y, text, ha="center", va="center", fontsize=10)
        return x, y

    def _arrow(self, start, end, colour="black", dashed=False):
        self.ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=colour,
                                          linewidth=1.6, linestyle="--" if dashed else "-"))


class SegmentationComparison:
    """Prediction of the single-model providers against the training labels of one frame.

    The OCT provider works on the horizontally mirrored en-face; its masks are mirrored back,
    and the native 128 × 512 OCT labels are stretched to the 512 × 512 prediction.
    """

    def __init__(self, frame: du.Frame, segmentation: dict) -> None:
        self.frame = frame
        labels = frame.training_labels
        oct_labels = np.stack([cv2.resize(mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                               for mask in labels["oct"]])
        self.pairs = {
            "fundus": (segmentation["fundus"].mask, labels["fundus"]),
            "oct": (segmentation["oct"].mask[:, :, ::-1], oct_labels),
        }
        self.runtime_s = {modality: segmentation[modality].runtime_ms / 1e3 for modality in ("fundus", "oct")}

    def describe(self) -> None:
        shapes = {modality: prediction.shape for modality, (prediction, _) in self.pairs.items()}
        print(f"{self.frame.name}: fundus masks {shapes['fundus']} in {self.runtime_s['fundus']:.1f} s, "
              f"OCT masks {shapes['oct']} in {self.runtime_s['oct']:.1f} s")

    def show(self, *, error_class: str = "vessels", panel_size: tuple[float, float] = (5.3, 5.4),
             save_path=None, display: bool = True):
        """Labels, prediction, and an error map of one class (white hit, green missed, magenta extra)."""
        channel = du.CLASS_NAMES.index(error_class)
        figure, axes = image_axes(2, 3, panel_size)
        for row, (modality, (prediction, target)) in zip(axes, self.pairs.items()):
            row[0].imshow(du.colour_mask(target))
            row[0].set_title(f"{modality}: labels")
            row[1].imshow(du.colour_mask(prediction))
            row[1].set_title(f"{modality}: prediction (single model)")
            row[2].imshow(self._errors(prediction[channel], target[channel]))
            row[2].set_title(f"{modality} {error_class}: Dice {du.dice(prediction[channel], target[channel]):.2f}")
        axes[0, 1].legend(handles=class_legend(), loc="lower left", fontsize=8, framealpha=0.85)
        figure.suptitle(f"{self.frame.name} (validation frame)", fontsize=13)
        return finish(figure, save_path, display)

    def show_prediction(self, *, legend_location: str = "lower left", panel_size: tuple[float, float] = (4.5, 4.8),
                        save_path=None, display: bool = True):
        """Each image next to its predicted masks: fundus, fundus masks, en-face, OCT masks."""
        figure, axes = image_axes(1, 4, panel_size)
        images = (self.frame.fundus, du.colour_mask(self.pairs["fundus"][0]),
                  self.frame.enface, du.colour_mask(self.pairs["oct"][0]))
        titles = ("color fundus image", "fundus segmentation", "OCT en-face", "OCT segmentation")
        for ax, image, title in zip(axes[0], images, titles):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
            ax.set_title(title)
        axes[0, 1].legend(handles=class_legend(), loc=legend_location, fontsize=8, framealpha=0.85)
        return finish(figure, save_path, display)

    def dice_table(self) -> None:
        print(f"{'Dice':<10}" + "".join(f"{name:>17}" for name in du.CLASS_NAMES))
        for modality, (prediction, target) in self.pairs.items():
            scores = [du.dice(p, t) for p, t in zip(prediction, target)]
            print(f"{modality:<10}" + "".join(f"{'absent' if np.isnan(s) else f'{s:.3f}':>17}" for s in scores))

    @staticmethod
    def _errors(prediction, target):
        image = np.zeros((*prediction.shape, 3), dtype=np.uint8)
        image[prediction & target] = (255, 255, 255)
        image[target & ~prediction] = (0, 210, 0)
        image[prediction & ~target] = (230, 0, 230)
        return image


class ValidationDiceVisualizer:
    """Validation Dice per class of the trained copies (splits) of the four models."""

    def __init__(self, tasks: dict[str, str] = du.SEGMENTATION_TASKS, splits: Sequence[int] = (0, 1, 2),
                 threshold: float = 0.5, absent: Sequence[tuple[str, str]] = (("OCT", "endoilluminator"),)) -> None:
        """``absent`` lists (modality, class) pairs without any validation frame; they are not plotted."""
        self.splits, self.threshold, self.absent = tuple(splits), threshold, set(absent)
        self.dice: dict[tuple[str, str], list[float]] = {}
        for slot, run in tasks.items():
            modality = "fundus" if slot.startswith("cf") else "OCT"
            for split in self.splits:
                sweep = json.loads((du.TRAINING / run.replace("split0", f"split{split}") / "thresholds.json")
                                   .read_text())["sweep"]
                at_threshold = min(sweep, key=lambda entry: abs(entry["threshold"] - threshold))
                for name, value in at_threshold["dice_by_class"].items():
                    self.dice.setdefault((modality, name), []).append(value)

    def show(self, *, show_std: bool = True, show_values: bool = True,
             figure_size: tuple[float, float] = (15, 5.5), save_path=None, display: bool = True):
        figure, axes = plt.subplots(1, 2, figsize=figure_size, sharey=True)
        for ax, modality in zip(axes, ("fundus", "OCT")):
            for column, name in enumerate(du.CLASS_NAMES):
                values = np.array(self.dice.get((modality, name), []), dtype=float)
                if (modality, name) in self.absent or len(values) == 0:
                    ax.text(column, 0.04, "not in any\nvalidation\nframe", ha="center", va="bottom", color="gray",
                            fontsize=9)
                    continue
                std = values.std() if show_std else 0.0
                ax.bar(column, values.mean(), width=0.6, color=np.array(du.CLASS_COLOURS[name]) / 255,
                       edgecolor="black", linewidth=1.2, yerr=std if show_std else None, capsize=6,
                       error_kw=dict(elinewidth=1.2, ecolor="black"))
                if show_values:
                    ax.text(column, values.mean() + std + 0.02, f"{values.mean():.3f}", ha="center", va="bottom",
                            fontsize=10)
            ax.set_xticks(range(len(du.CLASS_NAMES)), [CLASS_LABELS[name] for name in du.CLASS_NAMES])
            ax.set_title(f"{modality} models")
            ax.set_ylim(0, 1.08)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(f"validation Dice (threshold {self.threshold})")
        whiskers = ", whiskers = standard deviation" if show_std else ""
        figure.suptitle(f"Validation Dice per class: mean of the {len(self.splits)} trained copies{whiskers}",
                        fontsize=12)
        figure.tight_layout()
        return finish(figure, save_path, display)
