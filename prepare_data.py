#!/usr/bin/env python3
"""Проверка EuroSAT RGB v2 и разбиение на обучение и валидацию."""

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import tempfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
import sklearn
from PIL import Image
from sklearn.model_selection import train_test_split

SOURCE_RECORD = "https://zenodo.org/records/7711810"
SOURCE_URL = f"{SOURCE_RECORD}/files/EuroSAT_RGB.zip?download=1"
ARCHIVE_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
EXPECTED_COUNTS = {
    "AnnualCrop": 3000,
    "Forest": 3000,
    "HerbaceousVegetation": 3000,
    "Highway": 2500,
    "Industrial": 2500,
    "Pasture": 2000,
    "PermanentCrop": 2500,
    "Residential": 3000,
    "River": 2500,
    "SeaLake": 3000,
}
SEED = 42


def digest_file(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def verify_archive(path):
    if digest_file(path, "md5") != ARCHIVE_MD5:
        raise ValueError(f"{path} does not match the Zenodo v2 MD5 {ARCHIVE_MD5}")


def get_archive(path):
    if path.exists():
        verify_archive(path)
        return
    print(f"Downloading {SOURCE_URL}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        download = Path(temp) / path.name
        with urlopen(SOURCE_URL, timeout=90) as response, download.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify_archive(download)
        download.replace(path)


def archive_images(source):
    entries = {}
    for info in source.infolist():
        path = PurePosixPath(info.filename)
        if (
            info.is_dir()
            or path.suffix.lower() not in (".jpg", ".jpeg")
            or "__MACOSX" in path.parts
            or path.name.startswith(".")
        ):
            continue
        if path.parent.name not in EXPECTED_COUNTS:
            raise ValueError(f"Unexpected EuroSAT class in {info.filename}")
        # Из архива берём только имя класса и имя файла.
        relative = Path(path.parent.name) / path.name
        if relative in entries:
            raise ValueError(f"Duplicate path in EuroSAT archive: {relative}")
        entries[relative] = info

    counts = Counter(path.parent.name for path in entries)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected image counts in archive: {dict(counts)}")
    return entries


def extract_images(archive, root):
    with ZipFile(archive) as source:
        entries = archive_images(source)
        if not root.exists():
            print(f"Extracting {len(entries)} JPEGs to {root}", flush=True)
            # Переименовываем каталог после распаковки всех файлов.
            with tempfile.TemporaryDirectory(dir=root.parent) as temp:
                temp_root = Path(temp) / root.name
                for label in EXPECTED_COUNTS:
                    (temp_root / label).mkdir(parents=True)
                for relative, info in entries.items():
                    with source.open(info) as origin, (temp_root / relative).open("wb") as dest:
                        shutil.copyfileobj(origin, dest)
                temp_root.rename(root)
        return {relative: info.CRC for relative, info in sorted(entries.items())}


def check_images(root, checksums):
    actual = {
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
    }
    if actual != set(checksums):
        raise ValueError(f"JPEG filenames in {root} differ from the verified ZIP")
    hashes = {}
    for path, checksum in checksums.items():
        encoded = (root / path).read_bytes()
        if zlib.crc32(encoded) != checksum:
            raise ValueError(f"{root / path} differs from the verified ZIP")
        with Image.open(io.BytesIO(encoded)) as image:
            if image.mode != "RGB" or image.size != (64, 64):
                raise ValueError(f"{path}: expected RGB 64x64, got {image.mode} {image.size}")
            # Хеш пикселей совпадёт у файлов с одним снимком и разными метаданными.
            hashes[path] = hashlib.sha256(image.tobytes()).hexdigest()
    return hashes


def write_split(path, files):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("file", "label"))
        writer.writerows((file.as_posix(), file.parent.name) for file in files)


def plot_examples(root, train, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    randomizer = random.Random(SEED)
    fig, axes = plt.subplots(10, 4, figsize=(7.1, 15), layout="constrained")
    fig.suptitle("EuroSAT RGB training images", fontsize=14)
    for row, label in enumerate(EXPECTED_COUNTS):
        examples = randomizer.sample([path for path in train if path.parent.name == label], 4)
        for column, path in enumerate(examples):
            axis = axes[row, column]
            with Image.open(root / path) as image:
                axis.imshow(image, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for edge in axis.spines.values():
                edge.set_visible(False)
            if column == 0:
                axis.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def split_images(paths):
    labels = [path.parent.name for path in paths]
    # Стратификация сохраняет доли классов в обеих выборках.
    train, val = train_test_split(paths, test_size=0.2, stratify=labels, random_state=SEED)
    train, val = sorted(train), sorted(val)
    if set(train) & set(val) or set(train) | set(val) != set(paths):
        raise ValueError("Invalid train/validation partition")
    return train, val


def save_splits(split_dir, archive, train, val, hashes):
    shared_hashes = {hashes[path] for path in train} & {hashes[path] for path in val}
    split_dir.mkdir(parents=True, exist_ok=True)
    write_split(split_dir / "train.csv", train)
    write_split(split_dir / "val.csv", val)
    class_to_idx = {label: index for index, label in enumerate(EXPECTED_COUNTS)}
    (split_dir / "class_to_idx.json").write_text(json.dumps(class_to_idx, indent=2) + "\n")
    (split_dir / "pixel_hashes.txt").write_text("\n".join(sorted(set(hashes.values()))) + "\n")
    metadata = {
        "source_record": SOURCE_RECORD,
        "source_url": SOURCE_URL,
        "archive_version": "v2",
        "archive_md5": ARCHIVE_MD5,
        "archive_sha256": digest_file(archive, "sha256"),
        "size": [64, 64],
        "image_mode": "RGB",
        "seed": SEED,
        "scikit_learn": sklearn.__version__,
        "split_method": "stratified random by image",
        "train": dict(sorted(Counter(path.parent.name for path in train).items())),
        "val": dict(sorted(Counter(path.parent.name for path in val).items())),
        "train_val_file_overlap": 0,
        "train_val_unique_pixel_overlap": len(shared_hashes),
        "unique_pixel_hashes": len(set(hashes.values())),
    }
    (split_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return len(shared_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figure", type=Path, default=Path("results/figures/eurosat.png"))
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = args.data_dir / "EuroSAT_RGB.zip"
    root = args.data_dir / "EuroSAT_RGB"
    get_archive(archive)
    checksums = extract_images(archive, root)
    print("Checking image dimensions, RGB mode and decoded pixel hashes", flush=True)
    hashes = check_images(root, checksums)
    train, val = split_images(list(checksums))
    overlap = save_splits(args.data_dir / "splits", archive, train, val, hashes)
    plot_examples(root, train, args.figure)
    print(f"Verified {len(checksums)} RGB JPEGs. Train {len(train)}, validation {len(val)}.")
    print(f"Found {overlap} shared decoded pixel hashes across train/validation.")


if __name__ == "__main__":
    main()
