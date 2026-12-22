"""Оценивает сохранённые модели и строит графики по фиксированным выборкам."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

# Графики сохраняются в файлы. Графический интерфейс для запуска не требуется.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models import build_model
from prepare_test import read_reviewed_test
from train import (
    DATA_ROOT,
    NORMALIZATION,
    SPLIT_ROOT,
    ImageDataset,
    checkpoint_rank,
    model_output_dir,
    read_split,
    resolve_device,
    split_fingerprints,
    split_subset,
)

TEST_ROOT = Path("data/test")
PREDICTION_FIELDS = ["file", "true_label", "predicted_label", "confidence"]


@torch.inference_mode()
def predict(model, device, args, data_root, rows, class_to_idx, *, grayscale=False):
    """Возвращает предсказание для каждого файла и среднюю ошибку."""
    labels = sorted(class_to_idx, key=class_to_idx.get)
    dataset = ImageDataset(data_root, rows, class_to_idx, grayscale=grayscale)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    loss_sum = torch.zeros((), device=device)
    predictions = []
    # Без перемешивания индексы батча соответствуют порядку строк манифеста.
    offset = 0
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, targets.to(device), reduction="sum")
        scores, indices = logits.softmax(dim=1).max(dim=1)
        for actual, predicted, confidence in zip(
            targets.tolist(), indices.cpu().tolist(), scores.cpu().tolist(), strict=True
        ):
            predictions.append(
                {
                    "file": rows[offset]["file"],
                    "true_label": labels[actual],
                    "predicted_label": labels[predicted],
                    "confidence": confidence,
                }
            )
            offset += 1
    return predictions, loss_sum.item() / len(dataset)


def summarize(predictions, loss, labels):
    """Считает общие и поклассовые метрики в заданном порядке классов."""
    actual = [row["true_label"] for row in predictions]
    predicted = [row["predicted_label"] for row in predictions]
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "count": len(predictions),
        "loss": loss,
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in labels},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def save_predictions(path, predictions, *, include_source=False):
    fieldnames = [*PREDICTION_FIELDS, "source"] if include_source else PREDICTION_FIELDS
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)


def save_history_plot(path, history, best_epoch):
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, key, title, scale in (
        (axes[0], "loss", "Cross-entropy loss", 1),
        (axes[1], "accuracy", "Accuracy (%)", 100),
    ):
        for split, label in (("train", "Train"), ("val", "Validation")):
            values = [float(row[f"{split}_{key}"]) * scale for row in history]
            axis.plot(epochs, values, label=label, marker="o" if len(epochs) < 12 else "")
        axis.axvline(best_epoch, color="grey", linestyle="--", label="Best epoch")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_confusion_plot(path, matrix, labels, title):
    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    threshold = max(map(max, matrix)) / 2
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            axis.text(
                column_index,
                row_index,
                count,
                ha="center",
                va="center",
                color="white" if count > threshold else "#1a1a1a",
            )
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set(title=title, xlabel="Предсказанный класс", ylabel="Истинный класс")
    figure.colorbar(heatmap, ax=axis, label="Images", fraction=0.04, pad=0.04)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def diverse_examples(predictions, correct, limit=6):
    """Сначала выбирает по одному примеру из разных классов."""
    matching = [
        row for row in predictions if (row["true_label"] == row["predicted_label"]) == correct
    ]
    first_by_class = {}
    for row in matching:
        first_by_class.setdefault(row["true_label"], row)
    varied = list(first_by_class.values())
    seen_files = {row["file"] for row in varied}
    return (varied + [row for row in matching if row["file"] not in seen_files])[:limit]


def save_example_plot(path, predictions, test_root, *, grayscale=False):
    figure, axes = plt.subplots(2, 6, figsize=(16, 5.7), layout="constrained")
    for index, (correct, heading) in enumerate(((True, "Correct"), (False, "Incorrect"))):
        examples = diverse_examples(predictions, correct)
        for axis in axes[index]:
            axis.axis("off")
        if not examples:
            axes[index, 0].set_title(f"{heading}\nNo examples")
        for axis, row in zip(axes[index], examples):
            with Image.open(test_root / row["file"]) as image:
                if grayscale:
                    image = image.convert("L").convert("RGB")
                axis.imshow(image, interpolation="nearest")
            axis.set_title(
                f"{heading} · {Path(row['file']).name}\n"
                f"True: {row['true_label']}\n"
                f"Pred: {row['predicted_label']} ({row['confidence']:.1%})",
                fontsize=8,
            )
    figure.savefig(path, dpi=150)
    plt.close(figure)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_checkpoint_data(checkpoint, class_to_idx, split_root):
    """Проверяет, что при оценке используются те же метки и выборки."""
    if (
        checkpoint["class_to_idx"] != class_to_idx
        or checkpoint["normalization"] != NORMALIZATION
        or checkpoint["split_sha256"] != split_fingerprints(split_root)
    ):
        raise ValueError("The checkpoint and current class mapping, normalization or splits differ")


def read_history(output):
    with (output / "history.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify_best_epoch(checkpoint, history):
    """Сверяет сохранённые веса с лучшей эпохой в журнале обучения."""
    if not history:
        raise ValueError("history.csv has no epochs")
    best = max(
        history,
        key=lambda row: checkpoint_rank(float(row["val_accuracy"]), float(row["val_loss"])),
    )
    if (
        checkpoint["epoch"] != int(best["epoch"])
        or checkpoint["val_accuracy"] != float(best["val_accuracy"])
        or checkpoint["val_loss"] != float(best["val_loss"])
    ):
        raise ValueError(
            "best.pt does not match the highest-ranked validation epoch in history.csv"
        )


def load_saved_model(checkpoint, device):
    # Сохранённые веса целиком заменят начальные. Скачивать ImageNet не нужно.
    model = build_model(checkpoint["model"], len(checkpoint["class_to_idx"]), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def evaluation_splits(args, class_to_idx):
    val_rows = read_split(SPLIT_ROOT, "val")
    if args.smoke_test:
        val_rows = split_subset(val_rows, per_class=2)

    splits = [("val", DATA_ROOT, val_rows, "EuroSAT validation", None)]
    if args.smoke_test or args.val_only:
        return splits

    test_rows, test_identity = read_reviewed_test(TEST_ROOT, class_to_idx)
    # Для сравнения моделей состав внешнего теста должен совпадать с прошлой оценкой.
    for report in sorted(Path("results").glob("*/metrics.json")):
        previous_test = json.loads(report.read_text(encoding="utf-8")).get("test")
        if previous_test and previous_test["identity"] != test_identity:
            raise ValueError(f"The test data differ from the frozen set recorded in {report}")
    splits.append(("test", TEST_ROOT, test_rows, "External test", test_identity))
    return splits


def evaluate_splits(model, device, args, splits, output, class_to_idx, *, grayscale=False):
    labels = sorted(class_to_idx, key=class_to_idx.get)
    figures = output / "figures"
    metrics = {}
    for split, data_root, rows, title, identity in splits:
        if not rows:
            continue
        predictions, loss = predict(
            model, device, args, data_root, rows, class_to_idx, grayscale=grayscale
        )
        summary = summarize(predictions, loss, labels)
        metrics[split] = summary
        save_predictions(output / f"{split}_predictions.csv", predictions)
        save_confusion_plot(
            figures / f"{split}_confusion_matrix.png", summary["confusion_matrix"], labels, title
        )
        if split == "test":
            summary["identity"] = identity
            save_example_plot(
                figures / "test_examples.png", predictions, data_root, grayscale=grayscale
            )
        print(
            f"{title} ({summary['count']} images), "
            f"accuracy={summary['accuracy']:.4f}, macro F1={summary['macro_f1']:.4f}"
        )
    return metrics


def evaluate(args):
    device = resolve_device(args.device)
    output = args.output_dir or model_output_dir(args.model, args.smoke_test, args.grayscale)
    checkpoint_file = output / "best.pt"
    if not checkpoint_file.is_file():
        raise ValueError(f"{checkpoint_file} is missing. Train the requested model first.")
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    if checkpoint["model"] != args.model or checkpoint["smoke_test"] != args.smoke_test:
        raise ValueError("The checkpoint is for a different model or run type")
    grayscale = checkpoint.get("grayscale", False)
    if args.grayscale and not grayscale:
        raise ValueError("The checkpoint was trained on RGB images, not grayscale")
    other_color_dir = model_output_dir(args.model, args.smoke_test, not grayscale)
    if output.resolve() == other_color_dir.resolve():
        raise ValueError(f"The checkpoint color mode does not match {output}")

    class_to_idx = json.loads((SPLIT_ROOT / "class_to_idx.json").read_text(encoding="utf-8"))
    verify_checkpoint_data(checkpoint, class_to_idx, SPLIT_ROOT)
    splits = evaluation_splits(args, class_to_idx)
    history = read_history(output)
    verify_best_epoch(checkpoint, history)
    model = load_saved_model(checkpoint, device)

    metrics = {
        "model": args.model,
        "best_epoch": checkpoint["epoch"],
        "smoke_test": args.smoke_test,
        "grayscale": grayscale,
        "device": str(device),
        "classes": sorted(class_to_idx, key=class_to_idx.get),
        "checkpoint_sha256": file_digest(checkpoint_file),
        "split_sha256": checkpoint["split_sha256"],
    }
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    save_history_plot(figures / "learning_curves.png", history, checkpoint["epoch"])
    metrics.update(
        evaluate_splits(model, device, args, splits, output, class_to_idx, grayscale=grayscale)
    )

    # Отдельный отчёт валидации сохраняет прежний отчёт по внешнему тесту.
    report_path = output / ("val_metrics.json" if args.val_only else "metrics.json")
    report_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("simple_cnn", "resnet18"), required=True)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grayscale", action="store_true", help="use the grayscale run directory")
    parser.add_argument(
        "--output-dir", type=Path, help="directory containing a custom training run"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test", action="store_true", help="evaluate the smoke checkpoint")
    mode.add_argument("--val-only", action="store_true", help="evaluate without external test data")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative number of workers")
    if args.smoke_test and args.output_dir is not None:
        parser.error("--smoke-test uses smoke_results/")
    try:
        evaluate(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Evaluation failed. {error}\n")


if __name__ == "__main__":
    main()
