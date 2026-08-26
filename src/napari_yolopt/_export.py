from __future__ import annotations

import csv
import os
from typing import Iterable, List

import numpy as np
import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt

from napari_yolopt._io import write_boxes_csv, write_shapes_csv


def _read_master_areas(master_path: str) -> tuple[np.ndarray, str]:
    """Read area values and unit label from an all_areas.csv file."""
    values: List[float] = []
    unit = "px^2"
    if not os.path.exists(master_path):
        return np.asarray(values, dtype=float), unit

    with open(master_path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            area_m2 = row.get("area_m2", "").strip()
            if area_m2:
                try:
                    values.append(float(area_m2) * 1e18)
                    unit = "nm^2"
                except ValueError:
                    pass
                continue
            area_px = row.get("area_px", row.get("area", "")).strip()
            if area_px:
                try:
                    values.append(float(area_px))
                except ValueError:
                    pass
    return np.asarray(values, dtype=float), unit


def _plot_master_histogram(master_path: str) -> None:
    """Write a normalized PSD histogram next to the master CSV file."""

    values, unit = _read_master_areas(master_path)
    out_path = os.path.splitext(master_path)[0] + ".png"

    if values.size == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No particles", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    mean = float(np.mean(values))
    median = float(np.median(values))
    std = float(np.std(values))
    bins = max(1, min(50, values.size))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        values,
        bins=bins,
        density=True,
        color="steelblue",
        edgecolor="black",
        alpha=0.7,
    )

    ax.axvline(
        mean,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"mean = {mean:.3g} {unit}",
    )
    ax.axvline(
        median,
        color="green",
        linestyle="-.",
        linewidth=2,
        label=f"median = {median:.3g} {unit}",
    )
    ax.axvspan(mean - std, mean + std, color="red", alpha=0.1)

    # Error-bar tick at the top of the plot showing mean ± std.
    y_top = ax.get_ylim()[1]
    ax.errorbar(
        [mean],
        [y_top * 0.95],
        xerr=[std],
        fmt="o",
        color="darkred",
        capsize=5,
        label=f"±1 std = {std:.3g} {unit}",
    )

    ax.set_xlabel(f"Particle area ({unit})")
    ax.set_ylabel("Normalized frequency")
    ax.set_title(f"Particle size distribution (N = {values.size})")
    ax.legend(loc="best")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_boxes_csv(path: str, boxes: np.ndarray) -> None:
    write_boxes_csv(path, boxes)


def save_polygons_csv(
    path: str, shapes: Iterable[np.ndarray], shape_types: Iterable[str]
) -> None:
    write_shapes_csv(path, shapes, shape_types)


def update_master_csv(
    master_path: str,
    image_name: str,
    boxes: np.ndarray,
    included: np.ndarray,
    pixel_size_m: float | None = None,
    areas_px: np.ndarray | None = None,
) -> None:
    rows = []
    if os.path.exists(master_path):
        with open(master_path, "r", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("image_name") != image_name:
                    area_px = row.get("area_px")
                    area_m2 = row.get("area_m2")
                    if area_px is None and area_m2 is None:
                        legacy_area = row.get("area")
                        area_px = legacy_area
                        area_m2 = None
                    rows.append(
                        {
                            "image_name": row.get("image_name"),
                            "box_id": row.get("box_id"),
                            "area_px": area_px,
                            "area_m2": area_m2,
                        }
                    )

    for idx, box in enumerate(boxes):
        if not included[idx]:
            continue
        if areas_px is not None and idx < len(areas_px):
            area_px = float(areas_px[idx])
        else:
            x_min, y_min, x_max, y_max = box
            area_px = max(0.0, (x_max - x_min) * (y_max - y_min))
        area_m2 = (
            area_px * (pixel_size_m**2) if pixel_size_m is not None else None
        )
        rows.append(
            {
                "image_name": image_name,
                "box_id": str(idx),
                "area_px": f"{area_px}",
                "area_m2": f"{area_m2}" if area_m2 is not None else "",
            }
        )

    with open(master_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["image_name", "box_id", "area_px", "area_m2"]
        )
        writer.writeheader()
        writer.writerows(rows)

    _plot_master_histogram(master_path)
