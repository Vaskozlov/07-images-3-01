"""Обучает две ResNet-18 и проверяет их на одинаковых смешанных выборках."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from evaluate import (
    file_digest,
    load_saved_model,
    predict,
    read_history,
    save_confusion_plot,
    save_history_plot,
    save_predictions,
    summarize,
    verify_best_epoch,
    verify_checkpoint_data,
)
from prepare_test import read_reviewed_test
from train import (
    MODEL_DEFAULTS,
    SPLIT_ROOT,
    read_split,
    resolve_device,
    train,
)

ARMS = ("control", "mixed")
SPLITS = ("train", "val", "test")
SOURCES = ("EuroSAT", "BigEarthNet")
DATA = Path("data")
MIXED = Path("mixed")
LEGACY_TEST = DATA / "test"
MODEL = "resnet18"
SPLIT_TITLES = {
    "val": "Mixed validation",
    "test": "Mixed test",
    "legacy_test": "Original external test",
}


def euro_labels(rows):
    return {row["file"]: row["label"] for row in rows if row["source"] == "EuroSAT"}


def verify_comparison(rows, digests):
    """Обеспечивает равные условия проверки обеих моделей."""
    for split in ("val", "test"):
        if digests["control"][split] != digests["mixed"][split]:
            raise ValueError(f"Comparison requires the same {split} manifest in both arms")

    train_control = rows["control"]["train"]
    train_mixed = rows["mixed"]["train"]
    if {r["source"] for r in train_control} != {"EuroSAT"}:
        raise ValueError("The control must use EuroSAT training data")
    if euro_labels(train_control) != euro_labels(train_mixed):
        raise ValueError("Training arms must use the same EuroSAT files and labels")


def verify_arm_splits(arm, splits, class_to_idx, legacy_rows):
    """Проверяет источники, классы и отсутствие точных копий."""
    data_root = DATA.resolve()
    used_paths = set()
    # Считаем первый внешний тест уже занятым, чтобы он не попал в новую выборку.
    used_hashes = {row["rgb_sha256"] for row in legacy_rows}
    for split, subset in splits.items():
        sources = {"EuroSAT"} if (arm, split) == ("control", "train") else set(SOURCES)
        if {row["source"] for row in subset} != sources:
            raise ValueError(f"{arm}/{split}: expected sources {sorted(sources)}")
        if {row["label"] for row in subset} != set(class_to_idx):
            raise ValueError(f"{arm}/{split}: incomplete or invalid class coverage")
        for row in subset:
            path = (DATA / row["file"]).resolve()
            if not path.is_relative_to(data_root) or path in used_paths:
                raise ValueError(f"{arm}/{split}: invalid or overlapping path {path}")
            pixel_hash = row["rgb_sha256"]
            if pixel_hash in used_hashes:
                raise ValueError(f"{arm}/{split}: duplicate pixels at {path}")
            used_paths.add(path)
            used_hashes.add(pixel_hash)


def read_protocol():
    class_to_idx = json.loads((SPLIT_ROOT / "class_to_idx.json").read_text(encoding="utf-8"))
    rows, digests = {}, {}
    for arm in ARMS:
        root = MIXED / "splits" / arm
        if json.loads((root / "class_to_idx.json").read_text(encoding="utf-8")) != class_to_idx:
            raise ValueError(f"{root} has a different class mapping")
        rows[arm] = {split: read_split(root, split) for split in SPLITS}
        digests[arm] = {split: file_digest(root / f"{split}.csv") for split in SPLITS}
    verify_comparison(rows, digests)

    legacy_rows, legacy_identity = read_reviewed_test(LEGACY_TEST, class_to_idx)
    metadata = json.loads((MIXED / "splits/metadata.json").read_text(encoding="utf-8"))
    if legacy_identity["manifest_sha256"] != metadata["legacy_manifest_sha256"]:
        raise ValueError("The original external test manifest changed since split preparation")

    for arm in ARMS:
        verify_arm_splits(arm, rows[arm], class_to_idx, legacy_rows)
    return class_to_idx, rows, digests, (legacy_rows, legacy_identity)


def verify_images(splits):
    """Сверяет декодированные RGB-пиксели с манифестом."""
    for rows in splits.values():
        for row in rows:
            path = DATA / row["file"]
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (64, 64):
                    raise ValueError(f"Expected 64 × 64 RGB at {path}")
                pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if pixel_hash != row["rgb_sha256"]:
                raise ValueError(f"{path} changed since the manifest was written")


def train_arm(args, rows, digests):
    args.output_dir = MIXED / "results" / args.arm
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity_file = args.output_dir / "dataset_sha256.json"
    if identity_file.exists() and json.loads(identity_file.read_text(encoding="utf-8")) != digests:
        raise ValueError(f"{args.output_dir} already contains results for a different dataset")
    verify_images(rows)
    identity_file.write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    args.model = MODEL
    args.epochs = MODEL_DEFAULTS[MODEL]["epochs"]
    args.batch_size = MODEL_DEFAULTS[MODEL]["batch_size"]
    args.seed = 42
    args.smoke_test = False
    train(args, data_root=DATA, split_root=MIXED / "splits" / args.arm)


def load_best(arm, output, class_to_idx, digests):
    if json.loads((output / "dataset_sha256.json").read_text(encoding="utf-8")) != digests:
        raise ValueError(f"{arm}: split manifests changed since training")
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    history = read_history(output)
    epochs = MODEL_DEFAULTS[MODEL]["epochs"]
    if config["completed_epochs"] != epochs or len(history) != epochs:
        raise ValueError(f"{arm}: complete all {epochs} training epochs before evaluation")
    checkpoint_path = output / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != MODEL or checkpoint["smoke_test"]:
        raise ValueError(f"{arm}: checkpoint does not match the model and dataset")
    verify_checkpoint_data(checkpoint, class_to_idx, MIXED / "splits" / arm)
    verify_best_epoch(checkpoint, history)
    return checkpoint, history, file_digest(checkpoint_path)


def bigearthnet_scores(predictions, labels):
    """Считает общую долю верных ответов, а для каждого класса — число снимков и полноту."""
    per_class = {}
    for label in labels:
        class_predictions = [row for row in predictions if row["true_label"] == label]
        if class_predictions:
            count = len(class_predictions)
            correct = sum(row["predicted_label"] == label for row in class_predictions)
            per_class[label] = {"support": count, "recall": correct / count}

    count = len(predictions)
    correct = sum(row["true_label"] == row["predicted_label"] for row in predictions)
    return {"count": count, "accuracy": correct / count, "per_class": per_class}


def source_scores(predictions, labels):
    eurosat = [row for row in predictions if row["source"] == "EuroSAT"]
    bigearthnet = [row for row in predictions if row["source"] == "BigEarthNet"]
    eurosat_scores = summarize(eurosat, None, labels)
    # Ошибка по источникам не накапливается во время общего прохода модели.
    del eurosat_scores["loss"]
    # В BigEarthNet нет Highway, поэтому метрики по классам охватывают только имеющиеся классы.
    return {"EuroSAT": eurosat_scores, "BigEarthNet": bigearthnet_scores(bigearthnet, labels)}


def evaluate_splits(arm, model, device, args, class_to_idx, rows, legacy):
    output = MIXED / "results" / arm
    labels = sorted(class_to_idx, key=class_to_idx.get)
    legacy_rows, legacy_identity = legacy
    metrics = {}
    for split, title in SPLIT_TITLES.items():
        is_legacy = split == "legacy_test"
        root, subset = (LEGACY_TEST, legacy_rows) if is_legacy else (DATA, rows[split])
        predictions, loss = predict(model, device, args, root, subset, class_to_idx)
        scores = summarize(predictions, loss, labels)
        if is_legacy:
            scores["identity"] = legacy_identity
        else:
            for prediction, row in zip(predictions, subset, strict=True):
                prediction["source"] = row["source"]
            scores["by_source"] = source_scores(predictions, labels)
        metrics[split] = scores
        save_predictions(
            output / f"{split}_predictions.csv", predictions, include_source=not is_legacy
        )
        save_confusion_plot(
            output / "figures" / f"{split}_confusion_matrix.png",
            scores["confusion_matrix"],
            labels,
            title,
        )
        print(
            f"{arm} {split} ({scores['count']})  accuracy={scores['accuracy']:.4f}  "
            f"macro F1={scores['macro_f1']:.4f}",
            flush=True,
        )
    return metrics


def evaluate_arm(arm, device, args, class_to_idx, rows, digests, legacy):
    output = MIXED / "results" / arm
    checkpoint, history, checkpoint_digest = load_best(arm, output, class_to_idx, digests)
    model = load_saved_model(checkpoint, device)
    metrics = {
        "arm": arm,
        "model": MODEL,
        "classes": sorted(class_to_idx, key=class_to_idx.get),
        "device": str(device),
        "best_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_digest,
        "split_sha256": digests,
    }
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    save_history_plot(figures / "learning_curves.png", history, checkpoint["epoch"])
    metrics.update(evaluate_splits(arm, model, device, args, class_to_idx, rows, legacy))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def evaluate_experiment(args, class_to_idx, rows, digests, legacy):
    device = resolve_device(args.device)
    # Общие манифесты уже сверены, поэтому одинаковые файлы проверяем один раз.
    verify_images({name: rows["mixed"][name] for name in ("val", "test")})
    for arm in ARMS:
        evaluate_arm(arm, device, args, class_to_idx, rows[arm], digests[arm], legacy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--arm", choices=ARMS, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--batch-size", type=int, default=128)
    for command, workers in ((training, 4), (evaluation, 0)):
        command.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
        command.add_argument("--num-workers", type=int, default=workers)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.command == "evaluate" and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        classes, rows, digests, legacy = read_protocol()
        if args.command == "train":
            train_arm(args, rows[args.arm], digests[args.arm])
        else:
            evaluate_experiment(args, classes, rows, digests, legacy)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"Mixed experiment failed. {error}\n")


if __name__ == "__main__":
    main()
