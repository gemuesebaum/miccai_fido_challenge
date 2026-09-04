"""Presence and pixel-extent statistics from the semantic mask cache metadata.

Reads the per-case rows written by ``scripts/prepare_semantic_mask_cache.py``
(``class_frequency_metadata.jsonl``) and aggregates them overall and per
scenario, for both the CF and OCT modalities. The precomputed
``class_frequency_summary.json`` only holds the overall aggregate; anything
grouped by scenario is recomputed here from the per-case rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def load_frequency_rows(source: str | Path) -> list[dict]:
    path = Path(source)
    if path.is_dir():
        path = path / "class_frequency_metadata.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class ClassFrequencyAnalyzer:
    """Aggregate class presence and pixel extent from the mask-cache metadata."""

    def __init__(self, source: str | Path | Iterable[dict]) -> None:
        self.source = source
        self.rows = (
            load_frequency_rows(source) if isinstance(source, (str, Path)) else list(source)
        )
        if not self.rows:
            raise ValueError("no class-frequency rows found")

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(sorted({row["modality"] for row in self.rows}))

    def class_names(self, modality: str) -> tuple[str, ...]:
        return tuple(self._rows(modality)[0]["pixel_count"].keys())

    def overall_table(self, modality: str) -> list[dict]:
        return self.table(modality, group_by=None)

    def scenario_table(self, modality: str) -> list[dict]:
        return self.table(modality, group_by="scenario")

    def table(self, modality: str, *, group_by: str | None = "scenario") -> list[dict]:
        """One row per (group, class): presence rate and pixel extent.

        ``group_by=None`` aggregates across every case for this modality;
        ``group_by="scenario"`` breaks the same statistics out per scenario.
        """
        rows = self._rows(modality)
        classes = self.class_names(modality)
        groups: dict[str, list[dict]] = {}
        for row in rows:
            key = row[group_by] if group_by else "all"
            groups.setdefault(key, []).append(row)
        output = []
        for group_name, members in sorted(groups.items()):
            total = len(members)
            for class_name in classes:
                present = [row for row in members if row["present"].get(class_name)]
                pixel_counts = np.asarray([row["pixel_count"][class_name] for row in members], dtype=float)
                fractions = pixel_counts / np.asarray([row["total_pixels"] for row in members], dtype=float)
                present_pixel_counts = pixel_counts[pixel_counts > 0]
                present_fractions = fractions[pixel_counts > 0]
                output.append({
                    "group": group_name, "class": class_name,
                    "cases_total": total, "cases_present": len(present),
                    "presence_rate": len(present) / total if total else 0.0,
                    "mean_pixels_when_present": float(present_pixel_counts.mean()) if len(present_pixel_counts) else 0.0,
                    "median_pixels_when_present": float(np.median(present_pixel_counts)) if len(present_pixel_counts) else 0.0,
                    "total_pixels_sum": float(pixel_counts.sum()),
                    "mean_area_fraction_when_present": float(present_fractions.mean()) if len(present_fractions) else 0.0,
                    "mean_area_fraction_unconditional": float(fractions.mean()),
                })
        return output

    def plot_presence_by_scenario(self, modality: str, *, figsize=(14, 6)):
        return self._grouped_bar(
            self.scenario_table(modality), value="presence_rate",
            title=f"{modality.upper()}: class presence rate by scenario",
            ylabel="Fraction of cases with the class present", figsize=figsize,
        )

    def plot_area_fraction_by_scenario(self, modality: str, *, figsize=(14, 6)):
        return self._grouped_bar(
            self.scenario_table(modality), value="mean_area_fraction_when_present",
            title=f"{modality.upper()}: mean area fraction by scenario (when present)",
            ylabel="Fraction of frame area", figsize=figsize,
        )

    def plot_overall_presence(self, modality: str, *, figsize=(8, 5)):
        table = self.overall_table(modality)
        figure, axis = plt.subplots(figsize=figsize)
        axis.bar([row["class"] for row in table], [row["presence_rate"] for row in table])
        axis.set(
            title=f"{modality.upper()}: overall class presence rate",
            ylabel="Fraction of cases", ylim=(0, 1),
        )
        axis.grid(axis="y", alpha=.2)
        figure.tight_layout(); return figure

    def plot_area_fraction_distribution(self, modality: str, *, figsize=(9, 5)):
        """Box plot of per-case area fraction (only cases where the class is present)."""
        rows = self._rows(modality)
        classes = self.class_names(modality)
        data = []
        for class_name in classes:
            fractions = [
                row["pixel_count"][class_name] / row["total_pixels"]
                for row in rows if row["present"].get(class_name)
            ]
            data.append(fractions if fractions else [0.0])
        figure, axis = plt.subplots(figsize=figsize)
        axis.boxplot(data, tick_labels=classes, showfliers=False)
        axis.set(
            title=f"{modality.upper()}: area-fraction spread when present",
            ylabel="Fraction of frame area",
        )
        axis.grid(axis="y", alpha=.2)
        figure.tight_layout(); return figure

    def analyze(self, *, show: bool = True) -> dict:
        report = {}
        for modality in self.modalities:
            report[modality] = {
                "overall_table": self.overall_table(modality),
                "scenario_table": self.scenario_table(modality),
                "presence_by_scenario": self.plot_presence_by_scenario(modality),
                "area_fraction_by_scenario": self.plot_area_fraction_by_scenario(modality),
                "overall_presence": self.plot_overall_presence(modality),
                "area_fraction_distribution": self.plot_area_fraction_distribution(modality),
            }
        if show:
            from IPython.display import display
            for modality, sub in report.items():
                display({"modality": modality})
                display(sub["overall_table"])
                display(sub["scenario_table"])
                for key in (
                    "presence_by_scenario", "area_fraction_by_scenario",
                    "overall_presence", "area_fraction_distribution",
                ):
                    display(sub[key])
        return report

    def _rows(self, modality: str) -> list[dict]:
        rows = [row for row in self.rows if row["modality"] == modality]
        if not rows:
            raise KeyError(f"no rows for modality {modality!r}")
        return rows

    @staticmethod
    def _grouped_bar(table, *, value, title, ylabel, figsize):
        groups = sorted({row["group"] for row in table})
        classes = sorted({row["class"] for row in table}, key=lambda name: [
            row["class"] for row in table
        ].index(name))
        by_group = {group: {row["class"]: row[value] for row in table if row["group"] == group} for group in groups}
        x = np.arange(len(groups))
        width = 0.8 / max(1, len(classes))
        figure, axis = plt.subplots(figsize=figsize)
        for index, class_name in enumerate(classes):
            axis.bar(
                x + index * width - 0.4 + width / 2,
                [by_group[group].get(class_name, 0.0) for group in groups],
                width, label=class_name,
            )
        axis.set(title=title, ylabel=ylabel, xticks=x, xticklabels=groups)
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=.2); axis.legend()
        figure.tight_layout(); return figure
