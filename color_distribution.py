"""Сравнивает распределения средних значений RGB на EuroSAT и внешнем тесте."""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCES = {
    "val": ("data/splits/val.csv", "data/EuroSAT_RGB"),
    "test": ("data/test/manifest.csv", "data/test"),
}
COLORS = {"val": "#255C8A", "test": "#AE451E"}


def image_means(split):
    manifest, image_root = SOURCES[split]
    labels, means = [], []
    with (ROOT / manifest).open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            with Image.open(ROOT / image_root / row["file"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            labels.append(row["label"])
            means.append(rgb.mean(axis=(0, 1)))
    return np.array(labels), np.array(means)


def save_table(samples):
    path = RESULTS / "color_distribution.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("split", "label", "count", "mean_r", "mean_g", "mean_b"))
        for split, (labels, means) in samples.items():
            groups = {"all": means}
            groups.update({label: means[labels == label] for label in sorted(set(labels))})
            for label, values in groups.items():
                writer.writerow((split, label, len(values), *values.mean(axis=0).round(2)))


def plot_channel(axis, values, split):
    ordered = np.sort(values)
    percentages = 100 * np.arange(1, len(ordered) + 1) / len(ordered)
    axis.step(
        np.r_[0, ordered, 255],
        np.r_[0, percentages, 100],
        where="post",
        color=COLORS[split],
        linestyle="-" if split == "val" else "--",
        linewidth=2,
    )
    if len(ordered) <= 10:
        axis.scatter(ordered, percentages, s=22, color=COLORS[split], zorder=3)


def save_figure(samples):
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.9), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.105, right=0.972, top=0.74, bottom=0.15, wspace=0.14, hspace=0.56)
    figure.text(0.105, 0.943, "Распределение средних значений RGB", fontsize=18, weight="bold")
    figure.legend(
        handles=[
            Line2D([], [], color=COLORS["val"], linewidth=2, label="Валидация EuroSAT"),
            Line2D([], [], color=COLORS["test"], linewidth=2, linestyle="--", label="Внешний тест"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.097, 0.906),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    for row, label in enumerate(("all", "SeaLake")):
        groups = {
            split: means if label == "all" else means[labels == label]
            for split, (labels, means) in samples.items()
        }
        counts = " и ".join(f"{len(values):,}".replace(",", " ") for values in groups.values())
        heading = "Все классы" if label == "all" else "Водоёмы · SeaLake"
        axes[row, 0].text(
            0,
            1.30,
            f"{heading} ({counts} снимков)",
            transform=axes[row, 0].transAxes,
            fontsize=11,
            weight="bold",
        )
        for index, (axis, channel) in enumerate(zip(axes[row], ("Красный", "Зелёный", "Синий"))):
            for split, values in groups.items():
                plot_channel(axis, values[:, index], split)
            axis.set_title(channel, fontsize=11, loc="left")
            axis.set(
                xlim=(0, 255),
                xticks=[0, 64, 128, 192, 255],
                ylim=(0, 106),
                yticks=[0, 25, 50, 75, 100],
            )
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(color="#DDE4EB", linewidth=0.8)
            axis.set_axisbelow(True)
    figure.supylabel("Доля снимков со средним ≤ x, %", x=0.025, fontsize=11)
    figure.supxlabel("Средняя интенсивность цветового канала на снимке (0–255)", y=0.071, fontsize=11)
    figure.text(
        0.105,
        0.026,
        "Значения до нормализации. Точки показывают 10 снимков SeaLake из внешнего теста.",
        color="#4F5861",
        fontsize=10,
    )
    figure.savefig(RESULTS / "figures/color_distribution.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    samples = {split: image_means(split) for split in SOURCES}
    save_table(samples)
    save_figure(samples)
