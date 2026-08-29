"""Visual checks for inverse-warped OCT training labels."""

from __future__ import annotations

import numpy as np


class OCTTargetVisualizer:
    """Display projection channels beside extracted OCT-space class masks."""

    def show(
        self,
        sample: dict,
        *,
        projection_names: tuple[str, ...] | None = None,
        class_names: tuple[str, ...] | None = None,
        threshold: float = 0.5,
        figsize: tuple[float, float] | None = None,
    ):
        import matplotlib.pyplot as plt

        inputs = np.asarray(sample["input"])
        target = np.asarray(sample["target"])
        valid = np.asarray(sample["valid"])[0]
        projection_names = projection_names or tuple(f"projection {i}" for i in range(len(inputs)))
        class_names = class_names or tuple(f"class {i}" for i in range(len(target)))
        columns = max(len(inputs), len(target))
        figure, axes = plt.subplots(
            2, columns, figsize=figsize or (3.3 * columns, 6.5), squeeze=False,
        )
        for column in range(columns):
            axes[0, column].axis("off"); axes[1, column].axis("off")
        for axis, image, name in zip(axes[0], inputs, projection_names, strict=False):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.set_title(name); axis.axis("off")
        for axis, mask, name in zip(axes[1], target, class_names, strict=False):
            rendered = np.ma.masked_where(valid <= 0, mask >= threshold)
            axis.imshow(inputs[0], cmap="gray", vmin=0, vmax=1)
            axis.imshow(rendered, cmap="autumn", alpha=.55, vmin=0, vmax=1)
            axis.contour(valid, levels=[.5], colors=["cyan"], linewidths=.7)
            axis.set_title(f"{name} ≥ {threshold:g}"); axis.axis("off")
        figure.suptitle(str(sample.get("case_id", "OCT target validation")))
        figure.tight_layout()
        return figure, axes
