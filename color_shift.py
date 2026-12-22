"""Проверяет чувствительность RGB-моделей к изменению цвета снимков SeaLake."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize

from evaluate import (
    file_digest,
    load_saved_model,
    read_history,
    verify_best_epoch,
    verify_checkpoint_data,
)
from models import MODEL_NAMES
from train import DATA_ROOT, NORMALIZATION, SPLIT_ROOT, read_split

LABEL = "SeaLake"
SHIFTS = ((0, 0, 0), (8, -5, -18))


def load_images(rows):
    images = []
    for row in rows:
        with Image.open(DATA_ROOT / row["file"]) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.int16))
    return np.stack(images)


def shift_images(images, shift):
    # Сдвиг применяется к исходным RGB-значениям, затем идёт обычная нормализация.
    rgb = np.clip(images + np.asarray(shift, dtype=np.int16), 0, 255)
    batch = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
    return normalize(batch, **NORMALIZATION)


@torch.inference_mode()
def predict_labels(model, batch, labels):
    return [
        labels[index]
        for images in batch.split(128)
        for index in model(images).argmax(dim=1).tolist()
    ]


def compare_saved_predictions(folder, checkpoint_path, rows, predictions):
    report_path = folder / "metrics.json"
    if not report_path.is_file() or not (folder / "val_predictions.csv").is_file():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["checkpoint_sha256"] != file_digest(checkpoint_path):
        return
    saved = {
        row["file"]: row["predicted_label"]
        for row in read_split(folder, "val_predictions")
        if row["true_label"] == LABEL
    }
    matches = sum(
        saved.get(row["file"]) == label for row, label in zip(rows, predictions, strict=True)
    )
    print(f"{folder.name}: исходные прогнозы совпали для {matches}/{len(rows)} снимков")


def evaluate_model(name, folder, rows, batches, class_to_idx):
    checkpoint_path = folder / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != name or checkpoint["smoke_test"] or checkpoint.get("grayscale"):
        raise ValueError(f"{checkpoint_path}: нужны веса полной RGB-модели {name}")
    verify_checkpoint_data(checkpoint, class_to_idx, SPLIT_ROOT)
    verify_best_epoch(checkpoint, read_history(folder))
    model = load_saved_model(checkpoint, torch.device("cpu")).eval()
    labels = sorted(class_to_idx, key=class_to_idx.get)
    for shift, batch in batches.items():
        predictions = predict_labels(model, batch, labels)
        if shift == (0, 0, 0):
            compare_saved_predictions(folder, checkpoint_path, rows, predictions)
        counts = Counter(predictions)
        yield {
            "model": name,
            "epoch": checkpoint["epoch"],
            "delta_r": shift[0],
            "delta_g": shift[1],
            "delta_b": shift[2],
            "count": len(rows),
            "correct": counts[LABEL],
            "predicted_forest": counts["Forest"],
            "accuracy": f"{counts[LABEL] / len(rows):.6f}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results"), help="Каталог с двумя RGB-запусками"
    )
    args = parser.parse_args()

    class_to_idx = json.loads((SPLIT_ROOT / "class_to_idx.json").read_text(encoding="utf-8"))
    rows = [row for row in read_split(SPLIT_ROOT, "val") if row["label"] == LABEL]
    images = load_images(rows)
    batches = {shift: shift_images(images, shift) for shift in SHIFTS}
    results = [
        record
        for name in MODEL_NAMES
        for record in evaluate_model(name, args.results_dir / name, rows, batches, class_to_idx)
    ]
    output = args.results_dir / "color_shift.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(output)


if __name__ == "__main__":
    main()
