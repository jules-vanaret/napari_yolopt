from __future__ import annotations

import csv
import os
from typing import Iterable, List

import numpy as np
from scipy.stats import lognorm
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


def _plot_master_histogram(master_path: str) -> str:
    """Write a PSD histogram of equivalent diameters next to the master CSV file.

    Returns the path of the saved PNG figure.
    """

    areas, area_unit = _read_master_areas(master_path)
    out_path = os.path.join(
        os.path.dirname(master_path), "particle_size_distribution.png"
    )

    if areas.size == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No particles", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path

    # Equivalent diameter of a disk with the same area.
    diameters = 2.0 * np.sqrt(areas / np.pi)
    unit = "nm" if area_unit == "nm^2" else "px"

    d_mean = float(np.mean(diameters))
    d_min = float(np.percentile(diameters, 2))
    d_max = float(np.percentile(diameters, 98))
    if d_max <= 0:
        d_max = float(np.max(diameters)) or 1.0

    bins = max(1, min(30, diameters.size))

    fig, ax = plt.subplots(figsize=(8, 5))
    counts, edges, patches = ax.hist(
        diameters,
        bins=bins,
        range=(d_min, d_max),
        weights=100 * np.ones(len(diameters)) / len(diameters),
        color="steelblue",
        edgecolor="black",
        alpha=0.7,
    )
    bin_width = edges[1] - edges[0] if len(edges) > 1 else d_max

    ax.axvline(
        d_mean,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"mean = {d_mean:.3g} {unit}",
    )

    # Log-normal fit on strictly positive diameters.
    pos = diameters[diameters > 0]
    if pos.size > 1:
        log_d = np.log(pos)
        mu = float(np.mean(log_d))
        sigma = float(np.std(log_d))
        gm = float(np.exp(mu))
        gsd = float(np.exp(sigma))
        median = gm
        mean_lognorm = float(np.exp(mu + 0.5 * sigma**2))

        x = np.linspace(max(pos.min() * 0.5, 1e-6), d_max, 300)
        pdf = lognorm.pdf(x, s=sigma, scale=np.exp(mu))
        curve = pdf * 100 * bin_width

        ax.plot(
            x,
            curve,
            color="darkorange",
            linewidth=2,
            label=(
                f"log-normal fit\n"
                f"μ={mu:.3g}, σ={sigma:.3g}\n"
                f"mean={mean_lognorm:.3g} {unit}"
            ),
        )

    ax.set_xlim(d_min, d_max)
    ax.set_xlabel(f"Equivalent diameter ({unit})")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(f"Particle size distribution (N = {diameters.size})")
    ax.legend(loc="best")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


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
