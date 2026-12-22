"""Обучение моделей, выбор лучших весов и запись истории по эпохам."""

import argparse
import csv
import hashlib
import json
import platform
import random
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import MODEL_NAMES, build_model

DATA_ROOT = Path("data/EuroSAT_RGB")
SPLIT_ROOT = Path("data/splits")
NORMALIZATION = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
MODEL_DEFAULTS = {
    "simple_cnn": {"epochs": 30, "batch_size": 128, "learning_rate": 0.001},
    "resnet18": {"epochs": 20, "batch_size": 64, "learning_rate": 0.0001},
}
WEIGHT_DECAY = 0.0001
HISTORY_FIELDS = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"]


class ImageDataset(Dataset):
    """Читает снимки и метки по списку из CSV."""

    def __init__(self, root, rows, class_to_idx, training=False, *, grayscale=False):
        self.root = root
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.grayscale = grayscale
        # Отражения показывают один и тот же участок в разных ориентациях.
        # На валидации и тесте используем снимки без случайных преобразований.
        augment = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
        steps = augment if training else []
        self.transform = transforms.Compose(
            [*steps, transforms.ToTensor(), transforms.Normalize(**NORMALIZATION)]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["file"]) as image:
            if self.grayscale:
                # Три одинаковых канала сохраняют вход и начальные веса обеих сетей.
                image = image.convert("L")
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_to_idx[row["label"]]


def resolve_device(name):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(device for device, supported in available.items() if supported)
    if not available.get(name):
        raise ValueError(f"Requested device {name!r} is unavailable. Try --device auto or cpu.")
    return torch.device(name)


def read_split(root, name):
    with (root / f"{name}.csv").open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def split_fingerprints(root):
    """Позволяет при оценке проверить, что списки снимков совпадают с использованными."""
    return {
        name: hashlib.sha256((root / f"{name}.csv").read_bytes()).hexdigest()
        for name in ("train", "val")
    }


def split_subset(rows, per_class):
    """Берёт по несколько снимков каждого класса для короткого запуска."""
    counts = Counter()
    subset = []
    for row in rows:
        label = row["label"]
        if counts[label] < per_class:
            subset.append(row)
            counts[label] += 1
    return subset


def checkpoint_rank(val_accuracy, val_loss):
    # При равной доле верных ответов выбираем веса с меньшей ошибкой.
    return val_accuracy, -val_loss


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Выполняет один проход по выборке и возвращает среднюю ошибку и точность."""
    training = optimizer is not None
    # На валидации Dropout отключён, а BatchNorm использует накопленные значения.
    model.train(training)
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_correct = torch.zeros((), device=device, dtype=torch.int32)
    total_images = 0
    context = nullcontext() if training else torch.inference_mode()

    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=loader.pin_memory)
            labels = labels.to(device, non_blocking=loader.pin_memory)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != (len(labels), len(loader.dataset.class_to_idx)):
                raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
            loss = loss_fn(logits, labels)
            if training:
                # Сначала вычисляем градиенты ошибки, затем обновляем веса сети.
                loss.backward()
                optimizer.step()

            # Учитываем размер батча, чтобы последний неполный батч имел меньший вес.
            total_images += len(labels)
            total_loss += loss.detach() * len(labels)
            total_correct += (logits.detach().argmax(dim=1) == labels).sum(dtype=torch.int32)

    # Копируем итоговые числа с устройства один раз за эпоху.
    return total_loss.item() / total_images, total_correct.item() / total_images


def save_checkpoint(path, model, config, metrics):
    """Сохраняет веса, порядок классов и данные для проверки при оценке."""
    checkpoint = {
        "model": config["model"],
        "model_state_dict": model.state_dict(),
        "class_to_idx": config["class_to_idx"],
        "normalization": config["normalization"],
        "grayscale": config["grayscale"],
        "split_sha256": config["split_sha256"],
        "smoke_test": config["smoke_test"],
        "epoch": metrics["epoch"],
        "val_accuracy": metrics["val_accuracy"],
        "val_loss": metrics["val_loss"],
    }
    # Заменяем предыдущий файл только после успешной записи.
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def write_config(output_dir, config):
    temporary_path = output_dir / "config.tmp"
    temporary_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_dir / "config.json")


def load_training_splits(split_root):
    """Проверяет метки и исключает повтор одного файла между выборками."""
    class_to_idx = json.loads((split_root / "class_to_idx.json").read_text(encoding="utf-8"))
    if sorted(class_to_idx.values()) != list(range(10)):
        raise ValueError("class_to_idx.json must map ten classes to unique indices 0 to 9.")

    rows = {name: read_split(split_root, name) for name in ("train", "val")}
    paths = {}
    for name, split_rows in rows.items():
        paths[name] = {row["file"] for row in split_rows}
        labels = {row["label"] for row in split_rows}
        if len(paths[name]) != len(split_rows) or labels != set(class_to_idx):
            raise ValueError(f"Invalid {name} split: repeated paths or unexpected set of labels.")
    if paths["train"] & paths["val"]:
        raise ValueError("Train and validation splits overlap.")
    return class_to_idx, rows


def create_loaders(args, data_root, rows, class_to_idx, device):
    """Собирает батчи для обучения и валидации."""
    if args.smoke_test:
        rows = {
            "train": split_subset(rows["train"], per_class=4),
            "val": split_subset(rows["val"], per_class=2),
        }

    loaders = {}
    grayscale = getattr(args, "grayscale", False)
    for name, split_rows in rows.items():
        training = name == "train"
        loaders[name] = DataLoader(
            ImageDataset(data_root, split_rows, class_to_idx, training, grayscale=grayscale),
            batch_size=args.batch_size,
            shuffle=training,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            pin_memory=device.type == "cuda",
            # Каждый загрузчик получает свой генератор с фиксированным начальным значением.
            generator=torch.Generator().manual_seed(args.seed),
        )
    return loaders


def create_run_config(args, model, device, loaders, split_root):
    """Собирает параметры и сведения, необходимые для повторения опыта."""
    parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    pretrained_weights = "ResNet18_Weights.IMAGENET1K_V1" if args.model == "resnet18" else None
    return {
        "model": args.model,
        "pretrained_weights": pretrained_weights,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "learning_rate": MODEL_DEFAULTS[args.model]["learning_rate"],
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss",
        "dtype": "float32",
        "trainable_parameters": parameters,
        "class_to_idx": loaders["train"].dataset.class_to_idx,
        "normalization": NORMALIZATION,
        "grayscale": loaders["train"].dataset.grayscale,
        "split_sha256": split_fingerprints(split_root),
        "train_count": len(loaders["train"].dataset),
        "val_count": len(loaders["val"].dataset),
        "smoke_test": args.smoke_test,
        "completed_epochs": 0,
    }


def measure_epoch(epoch, model, loaders, loss_fn, device, optimizer):
    """Обучает модель за одну эпоху, затем измеряет качество на валидации."""
    started = perf_counter()
    train_loss, train_accuracy = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
    val_loss, val_accuracy = run_epoch(model, loaders["val"], loss_fn, device)
    if not np.isfinite([train_loss, val_loss]).all():
        raise RuntimeError(f"Nonfinite loss at epoch {epoch}.")
    return {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "seconds": perf_counter() - started,
    }


def print_epoch(metrics, epochs):
    print(
        f"Epoch {metrics['epoch']:2d}/{epochs} | "
        f"train {metrics['train_loss']:.4f}, {metrics['train_accuracy']:.2%} | "
        f"val {metrics['val_loss']:.4f}, {metrics['val_accuracy']:.2%} | "
        f"{metrics['seconds']:.1f} s",
        flush=True,
    )


def train_epochs(model, loaders, device, output_dir, config):
    """Проводит обучение и сохраняет историю, лучшие и последние веса."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    epochs = config["epochs"]
    train_started = perf_counter()
    epoch_seconds = []
    best_rank = (-1.0, float("-inf"))
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            metrics = measure_epoch(epoch, model, loaders, loss_fn, device, optimizer)
            rank = checkpoint_rank(metrics["val_accuracy"], metrics["val_loss"])
            if rank > best_rank:
                save_checkpoint(output_dir / "best.pt", model, config, metrics)
                best_rank = rank
                config["best_epoch"] = epoch
            if epoch == epochs:
                save_checkpoint(output_dir / "last.pt", model, config, metrics)
            writer.writerow(metrics)
            file.flush()
            epoch_seconds.append(metrics["seconds"])
            config.update(
                completed_epochs=epoch,
                training_seconds=perf_counter() - train_started,
                mean_epoch_seconds=sum(epoch_seconds) / len(epoch_seconds),
            )
            write_config(output_dir, config)
            print_epoch(metrics, epochs)


def train(args, data_root=DATA_ROOT, split_root=SPLIT_ROOT):
    """Готовит данные и модель, затем запускает обучение."""
    device = resolve_device(args.device)
    # Фиксируем начальные значения до создания модели и загрузчиков.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    class_to_idx, rows = load_training_splits(split_root)
    loaders = create_loaders(args, data_root, rows, class_to_idx, device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrained = args.model == "resnet18"
    model = build_model(args.model, len(class_to_idx), pretrained=pretrained).to(device)
    config = create_run_config(args, model, device, loaders, split_root)
    write_config(output_dir, config)
    print(
        f"{args.model} on {device} | {config['trainable_parameters']:,} trainable parameters | "
        f"{config['train_count']:,} train and {config['val_count']:,} validation images",
        flush=True,
    )
    train_epochs(model, loaders, device, output_dir, config)


def training_parser():
    parser = argparse.ArgumentParser(description="Train a CNN on the EuroSAT RGB split.")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--grayscale", action="store_true", help="train on grayscale images")
    return parser


def model_output_dir(model, smoke_test, grayscale):
    root = Path("smoke_results" if smoke_test else "results")
    return root / (f"{model}_gray" if grayscale else model)


def apply_training_defaults(args, parser):
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range [0, 2**32).")

    # Результаты короткой проверки хранятся отдельно от полного опыта.
    if args.smoke_test:
        if args.output_dir is not None:
            parser.error("--smoke-test always writes to smoke_results/.")
        args.epochs = 1
        args.batch_size = min(args.batch_size or 16, 16)
        args.num_workers = 0 if args.num_workers is None else args.num_workers
        args.output_dir = model_output_dir(args.model, args.smoke_test, args.grayscale)
        return

    defaults = MODEL_DEFAULTS[args.model]
    args.epochs = args.epochs or defaults["epochs"]
    args.batch_size = args.batch_size or defaults["batch_size"]
    args.num_workers = 4 if args.num_workers is None else args.num_workers
    args.output_dir = args.output_dir or model_output_dir(args.model, False, args.grayscale)
    if args.output_dir.resolve().is_relative_to(Path("smoke_results").resolve()):
        parser.error("smoke_results is reserved for --smoke-test.")
    if any(
        args.output_dir.resolve() == model_output_dir(model, False, not args.grayscale).resolve()
        for model in MODEL_NAMES
    ):
        parser.error("--output-dir is reserved for runs with a different color mode.")


def main():
    parser = training_parser()
    args = parser.parse_args()
    apply_training_defaults(args, parser)
    try:
        train(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
