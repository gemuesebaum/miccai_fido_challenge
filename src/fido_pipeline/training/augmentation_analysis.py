"""High-level visual validation of the deployed training augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from fido_pipeline.data import FidoDataset

from .annotations import RawMicroscopeAnnotationReader
from .augmentation import (
    OCTAugmentationConfiguration, OCTSegmentationAugmentation, SHARED_GEOMETRY,
)
from .datasets import (
    InMemoryNativeFundusDataset, InMemoryNativeOCTProjectionDataset,
    MONAIFundusPatchDataset, TargetSubsetDataset,
)


class TrainingAugmentationAnalyzer:
    """Sample case IDs and visualize raw plus repeatedly augmented pairs."""

    COLORS = np.asarray([
        (1., .15, .15), (.15, 1., .25), (.15, .5, 1.),
        (1., .75, .1), (.85, .2, 1.), (.1, 1., 1.),
    ], dtype=np.float32)

    def __init__(
        self, raw_root: str | Path, *, modality: Literal["fundus", "oct"],
        seed: int = 0, device: str = "auto",
        oct_label_ids: Sequence[int] | None = None,
        fundus_profile: str = "hard",
        task: Literal["vessels", "tools"] = "vessels",
        fundus_mask_cache: str | Path = "data/processed/semantic_masks_v1/fundus_masks.npz",
        oct_mask_cache: str | Path = "data/processed/semantic_masks_v1/oct_masks.npz",
        oct_visualization_shape: tuple[int, int] = (512, 512),
        visualization_elastic_probability: float | None = None,
        visualization_elastic_minimum_px: float = 0.,
        visualization_elastic_maximum_px: float | None = None,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.modality = modality
        self.seed = int(seed)
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self.oct_label_ids = None if oct_label_ids is None else tuple(oct_label_ids)
        self.fundus_profile = fundus_profile
        self.task = task
        self.fundus_mask_cache = Path(fundus_mask_cache)
        self.oct_mask_cache = Path(oct_mask_cache)
        self.oct_visualization_shape = tuple(map(int, oct_visualization_shape))
        self.visualization_elastic_probability = visualization_elastic_probability
        self.visualization_elastic_minimum_px = float(visualization_elastic_minimum_px)
        self.visualization_elastic_maximum_px = visualization_elastic_maximum_px
        if task not in {"vessels", "tools"}:
            raise ValueError("task must be vessels or tools")
        raw = FidoDataset(self.raw_root)
        annotation_reader = RawMicroscopeAnnotationReader()
        if modality == "fundus":
            references = [ref for ref in raw.references if annotation_reader.available(ref)]
        elif modality == "oct":
            references = [
                ref for ref in raw.references
                if any((ref.volume_dir / "Segmentation").glob("*.png"))
            ]
        else:
            raise ValueError("modality must be fundus or oct")
        self.case_ids = tuple(ref.case_id for ref in references)
        if not self.case_ids:
            raise ValueError(f"no eligible {modality} cases found below {self.raw_root}")

    def show(
        self, *, number_of_cases: int = 3, augmentations_per_case: int = 4,
        indices: Sequence[int] | None = None, case_ids: Sequence[str] | None = None,
        input_channel: int | None = None, show_mask: bool = True,
        show_overlay: bool = True, overlay_alpha: float = .5,
        figsize_per_panel: tuple[float, float] = (4., 3.5),
    ):
        """Draw random or explicit cases with any number of augmented versions.

        ``indices`` address the analyzer's sorted eligible case list. Supplying
        neither indices nor case_ids draws ``number_of_cases`` reproducibly from
        ``seed``. Every case receives ``augmentations_per_case`` independent draws.
        """
        selected = self._select(number_of_cases, indices=indices, case_ids=case_ids)
        self._seed_everything()
        rows = len(selected) * (augmentations_per_case + 1)
        columns = 1 + int(show_mask) + int(show_overlay)
        figure, axes = plt.subplots(
            rows, columns, squeeze=False,
            figsize=(figsize_per_panel[0] * columns, figsize_per_panel[1] * rows),
        )
        row = 0
        for case_id in selected:
            sample, draws, class_names = self._load(case_id, augmentations_per_case)
            self._draw_row(
                axes[row], sample["input"], sample["target"],
                f"{case_id} · native", class_names, input_channel,
                show_mask, show_overlay, overlay_alpha,
            )
            row += 1
            for draw_index, draw in enumerate(draws, start=1):
                self._draw_row(
                    axes[row], draw["input"], draw["target"],
                    f"{case_id} · augmentation {draw_index}", class_names,
                    input_channel, show_mask, show_overlay, overlay_alpha,
                )
                row += 1
        figure.suptitle(
            f"{self.modality.upper()} · {self.task} · "
            f"{self.fundus_profile if self.modality == 'fundus' else 'OCT'} augmentation · seed {self.seed}", y=1.0,
        )
        figure.tight_layout()
        return figure

    def selected_case_ids(
        self, number_of_cases: int = 3, *, indices=None, case_ids=None,
    ) -> tuple[str, ...]:
        return self._select(number_of_cases, indices=indices, case_ids=case_ids)

    def compare_fundus_profiles(
        self, *, profiles: Sequence[str] = ("hard", "nnunet_v2"),
        number_of_cases: int = 2, augmentations_per_profile: int = 3,
        indices: Sequence[int] | None = None, case_ids: Sequence[str] | None = None,
        show_mask: bool = True, show_overlay: bool = True,
    ) -> dict[str, object]:
        if self.modality != "fundus":
            raise ValueError("profile comparison is available only for fundus")
        selected = self._select(number_of_cases, indices=indices, case_ids=case_ids)
        figures = {}
        for profile in profiles:
            analyzer = TrainingAugmentationAnalyzer(
                self.raw_root, modality="fundus", seed=self.seed,
                device=str(self.device), fundus_profile=profile, task=self.task,
                fundus_mask_cache=self.fundus_mask_cache,
                oct_mask_cache=self.oct_mask_cache,
            )
            figures[profile] = analyzer.show(
                augmentations_per_case=augmentations_per_profile,
                case_ids=selected, show_mask=show_mask, show_overlay=show_overlay,
            )
        return figures

    def show_structured_fundus(
        self, *, case_id: str | None = None,
        categories: Sequence[str] = ("major_vessel", "thin_vessel", "tool"),
        show_mask: bool = True, show_overlay: bool = True,
        overlay_alpha: float = .5,
        figsize_per_panel: tuple[float, float] = (4., 3.5),
    ):
        """Show the exact augmented tensors produced by structured sampling."""
        if self.modality != "fundus":
            raise ValueError("structured crops are available only for fundus")
        allowed = ("tool", "major_vessel", "thin_vessel", "context")
        invalid = set(categories) - set(allowed)
        if invalid:
            raise ValueError(f"unknown structured crop categories: {sorted(invalid)}")
        self._seed_everything()
        dataset, case_id = self._structured_source(case_id)
        augmented = MONAIFundusPatchDataset(
            dataset, (0,), samples_per_case=4, augment=True,
            augmentation_profile=self.fundus_profile,
            sampling_regime="structured",
        )
        category_index = {name: index for index, name in enumerate(allowed)}
        draws = [augmented[category_index[name]] for name in categories]
        columns = 1 + int(show_mask) + int(show_overlay)
        figure, axes = plt.subplots(
            len(draws), columns, squeeze=False,
            figsize=(figsize_per_panel[0] * columns, figsize_per_panel[1] * len(draws)),
        )
        for row, (requested, draw) in enumerate(zip(categories, draws, strict=True)):
            title = requested.replace("_", " ").title()
            self._draw_row(
                axes[row], draw["input"], draw["target"],
                f"{title} · exact model input", dataset.class_names, None,
                show_mask, show_overlay, overlay_alpha,
            )
        figure.suptitle(
            f"Structured fundus crops · {case_id} · {self.fundus_profile}", y=1.0,
        )
        figure.tight_layout()
        return figure

    def _structured_source(self, case_id):
        if case_id is not None:
            if case_id not in self.case_ids:
                raise KeyError(f"unknown eligible case ID: {case_id}")
            return self._fundus_dataset(case_id), case_id
        order = np.random.default_rng(self.seed).permutation(len(self.case_ids))
        for index in order:
            candidate = self.case_ids[int(index)]
            dataset = self._fundus_dataset(candidate)
            target = dataset[0]["target"]
            if target.any():
                return dataset, candidate
        raise ValueError("no fundus case containing both vessels and an operating tool was found")

    def _select(self, count, *, indices, case_ids):
        if indices is not None and case_ids is not None:
            raise ValueError("provide indices or case_ids, not both")
        if case_ids is not None:
            missing = set(case_ids) - set(self.case_ids)
            if missing:
                raise KeyError(f"unknown eligible case IDs: {sorted(missing)}")
            return tuple(case_ids)
        if indices is not None:
            return tuple(self.case_ids[int(index)] for index in indices)
        count = min(int(count), len(self.case_ids))
        if count < 1:
            raise ValueError("number_of_cases must be positive")
        chosen = np.random.default_rng(self.seed).choice(len(self.case_ids), count, replace=False)
        return tuple(self.case_ids[int(index)] for index in chosen)

    def _seed_everything(self):
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        try:
            from monai.utils import set_determinism
            set_determinism(seed=self.seed)
        except ModuleNotFoundError:
            pass

    def _load(self, case_id, count):
        if self.modality == "fundus":
            dataset = self._fundus_dataset(case_id)
            augmented = MONAIFundusPatchDataset(
                dataset, (0,), augment=True,
                augmentation_profile=self.fundus_profile,
                sampling_regime="structured" if self.task == "vessels" else "weighted",
                patch_shape=(
                    tuple(dataset[0]["input"].shape[-2:])
                    if self.task == "tools" else (512, 512)
                ),
                preserve_full_frame=self.task == "tools",
                vessel_elastic_probability=self.visualization_elastic_probability,
                vessel_minimum_displacement_px=self.visualization_elastic_minimum_px,
                vessel_maximum_displacement_px=self.visualization_elastic_maximum_px,
            )
            draws = [augmented[0] for _ in range(count)]
        else:
            dataset = InMemoryNativeOCTProjectionDataset(
                self.raw_root, case_ids=(case_id,),
                semantic_mask_cache=self.oct_mask_cache,
            )
            requested = (
                ("vessels",) if self.task == "vessels"
                else tuple(name for name in dataset.class_names if name != "vessels")
            )
            dataset = TargetSubsetDataset(dataset, requested)
            transform = OCTSegmentationAugmentation(OCTAugmentationConfiguration(
                # The inspection view is deliberately square and fixed to the
                # STD channel. Training retains its independently configured
                # projection modes and spatial shape.
                output_shape=self.oct_visualization_shape,
                projection_mode_probabilities=(1., 0., 0., 0.),
                elastic_probability=(
                    (self.visualization_elastic_probability
                     if self.visualization_elastic_probability is not None
                     else SHARED_GEOMETRY.vessel_elastic_probability)
                    if self.task == "vessels" else 0.
                ),
                maximum_elastic_displacement_px=(
                    (self.visualization_elastic_maximum_px
                     if self.visualization_elastic_maximum_px is not None
                     else SHARED_GEOMETRY.vessel_maximum_displacement_px_at_512)
                    if self.task == "vessels" else 0.
                ),
                photometric_identity_probability=.15,
            )).to(self.device)
            sample = dataset[0]
            image = torch.from_numpy(sample["input"])[None].to(self.device)
            target = torch.from_numpy(sample["target"])[None].to(self.device)
            valid = torch.from_numpy(sample["valid"])[None].to(self.device)
            display_sample = dict(sample)
            display_sample["input"] = torch.nn.functional.interpolate(
                image, size=self.oct_visualization_shape,
                mode="bilinear", align_corners=False,
            )[0].cpu()
            display_sample["target"] = torch.nn.functional.interpolate(
                target, size=self.oct_visualization_shape, mode="nearest",
            )[0].cpu()
            display_sample["valid"] = torch.nn.functional.interpolate(
                valid, size=self.oct_visualization_shape, mode="nearest",
            )[0].cpu()
            draws = []
            for _ in range(count):
                output = transform(image, target, valid)
                draws.append({
                    "input": output[0][0].cpu(), "target": output[1][0].cpu(),
                    "valid": output[2][0].cpu(),
                })
            return display_sample, draws, dataset.class_names
        return dataset[0], draws, dataset.class_names

    def _fundus_dataset(self, case_id: str):
        dataset = InMemoryNativeFundusDataset(
            self.raw_root, case_ids=(case_id,),
            semantic_mask_cache=self.fundus_mask_cache,
        )
        requested = (
            ("vessels",) if self.task == "vessels"
            else tuple(name for name in dataset.class_names if name != "vessels")
        )
        return TargetSubsetDataset(dataset, requested)

    def _draw_row(
        self, axes, image, target, title, class_names, input_channel,
        show_mask, show_overlay, overlay_alpha,
    ):
        image = np.asarray(image)
        target = np.asarray(target) >= .5
        displayed = self._display_image(image, input_channel)
        color = self._color_mask(target)
        column = 0
        axes[column].imshow(displayed, cmap="gray" if displayed.ndim == 2 else None)
        axes[column].set_title(title); column += 1
        if show_mask:
            axes[column].imshow(color)
            axes[column].set_title("Mask · " + ", ".join(class_names)); column += 1
        if show_overlay:
            axes[column].imshow(displayed, cmap="gray" if displayed.ndim == 2 else None)
            axes[column].imshow(color, alpha=overlay_alpha)
            axes[column].set_title("Image + mask")
        for axis in axes:
            axis.axis("off")

    @staticmethod
    def _display_image(image, channel):
        if channel is not None:
            return image[int(channel)]
        if image.shape[0] == 3:
            return np.moveaxis(image, 0, -1).clip(0, 1)
        return image[0]

    def _color_mask(self, mask):
        color = np.zeros((*mask.shape[1:], 3), dtype=np.float32)
        count = np.zeros(mask.shape[1:], dtype=np.float32)
        for index, channel in enumerate(mask):
            color[channel] += self.COLORS[index % len(self.COLORS)]
            count[channel] += 1
        return color / np.maximum(count[..., None], 1)
