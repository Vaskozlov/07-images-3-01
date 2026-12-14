"""Подготовка выборок EuroSAT и BigEarthNet для смешанного эксперимента."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, PngImagePlugin
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

from prepare_crop_labels import CODES, MIN_COVERAGE, SHARDS, source_shard
from prepare_crop_labels import OUTPUT as LABELS_FILE
from prepare_test import BOX, REVISION

DATA = Path("data")
SPLITS = Path("mixed/splits")
ORIGINAL = DATA / "splits"
LEGACY_MANIFEST = DATA / "test" / "manifest.csv"
CAPS = {"train": 1200, "validation": 200, "test": 200}
SEED = 42
RADIUS_KM = 2.0
EARTH_RADIUS_KM = 6371.0088
FIELDS = (
    "file",
    "label",
    "source",
    "rgb_sha256",
    "source_id",
    "source_labels",
    "source_split",
    "source_shard",
    "source_url",
    "latitude",
    "longitude",
    "country",
    "tile",
    "patch_row",
    "patch_col",
    "acquisition_date",
    "crop_box",
    "annotation_method",
    "coverage",
    "clc_codes",
)
BEN_COLUMNS = (
    "image",
    "image_id",
    "label_names",
    "lat",
    "lon",
    "country",
    "tile",
    "patch_row",
    "patch_col",
    "acquisition_time",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def euro_rows(split):
    rows = []
    for row in read_csv(ORIGINAL / f"{split}.csv"):
        path = Path("EuroSAT_RGB") / row["file"]
        with Image.open(DATA / path) as image:
            if image.mode != "RGB" or image.size != (64, 64):
                raise ValueError(f"Expected a 64 by 64 RGB image: {path}")
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        rows.append(
            {
                "file": path.as_posix(),
                "label": row["label"],
                "source": "EuroSAT",
                "source_id": row["file"],
                "source_split": split,
                "rgb_sha256": pixel_hash,
                "source_url": "https://zenodo.org/records/7711810",
                "annotation_method": "EuroSAT",
            }
        )
    return rows


def load_candidates(split, shards, crop_labels, audit):
    candidates = []
    for shard in SHARDS[split]:
        path, url = source_shard(shard)
        parquet = pq.ParquetFile(path)
        shards[shard] = {
            "url": url,
            "sha256": sha256_file(path),
            "rows": parquet.metadata.num_rows,
        }
        for batch in parquet.iter_batches(columns=BEN_COLUMNS, batch_size=500):
            for row in batch.to_pylist():
                audit["scanned"] += 1
                annotation = crop_labels.get(row["image_id"])
                if annotation is None:
                    audit["no_label"] += 1
                    continue
                if not 4 <= row["acquisition_time"].month <= 10:
                    audit["excluded_month"] += 1
                    continue
                row["label"], row["coverage"], row["clc_codes"] = annotation
                row["source_shard"] = shard
                row["source_url"] = url
                candidates.append(row)
    random.Random(SEED).shuffle(candidates)
    return candidates


def save_crop(image, row):
    image_path = DATA / row["file"]
    image_path.parent.mkdir(exist_ok=True, parents=True)
    metadata = PngImagePlugin.PngInfo()
    year = row["acquisition_date"][:4]
    metadata.add_text(
        "Description",
        f"Contains modified Copernicus Sentinel data {year}. Central crop, "
        "single-label mapping. BigEarthNet v2 RGB / timm, CORINE Land Cover 2018, "
        "CDLA-Permissive-1.0.",
    )
    metadata.add_text("Source", row["source_url"])
    temporary = image_path.with_suffix(".tmp")
    image.save(temporary, format="PNG", pnginfo=metadata)
    temporary.replace(image_path)


def read_crop(row, used_hashes, audit):
    with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
        if source.mode != "RGB" or source.size != (120, 120):
            raise ValueError(f"Expected a 120 by 120 RGB source: {row['image_id']}")
        image = source.crop(BOX)
    # Исключаем слишком светлые фрагменты, например участки с плотной облачностью.
    bright_pixels = (np.asarray(image).min(axis=2) > 215).mean()
    if bright_pixels > 0.10:
        audit["bright_pixels"] += 1
        return None
    pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
    if pixel_hash in used_hashes:
        audit["duplicate_pixels"] += 1
        return None
    return image, pixel_hash


def crop_record(split, row, pixel_hash):
    source_id = row["image_id"]
    return {
        "file": f"mixed_rgb/{source_id}.png",
        "label": row["label"],
        "source": "BigEarthNet",
        "rgb_sha256": pixel_hash,
        "source_id": source_id,
        "source_labels": "|".join(row["label_names"]),
        "source_split": split,
        "source_shard": row["source_shard"],
        "source_url": row["source_url"],
        "latitude": row["lat"],
        "longitude": row["lon"],
        "country": row["country"],
        "tile": row["tile"],
        "patch_row": row["patch_row"],
        "patch_col": row["patch_col"],
        "acquisition_date": row["acquisition_time"].isoformat(),
        "crop_box": json.dumps(BOX),
        "annotation_method": "CORINE crop coverage (derived label)",
        "coverage": row["coverage"],
        "clc_codes": row["clc_codes"],
    }


def choose_crops(split, candidates, excluded, used, audit):
    # Сравниваем центры с исходным внешним тестом и уже собранными выборками.
    tree = BallTree(np.radians(excluded), metric="haversine")
    class_counts = Counter()
    accepted = []
    for row in candidates:
        label = row["label"]
        if class_counts[label] >= CAPS[split]:
            audit["class_cap"] += 1
            continue
        coords = (row["lat"], row["lon"])
        location = (row["tile"], row["patch_row"], row["patch_col"])
        centered = tuple(round(v, 5) for v in coords)
        source_id = row["image_id"]
        if source_id in used["ids"] or location in used["locations"] or centered in used["centers"]:
            audit["repeated_location_or_id"] += 1
            continue
        nearest, _ = tree.query(np.radians([coords]), k=1)
        if nearest[0, 0] * EARTH_RADIUS_KM < RADIUS_KM:
            audit["geographic_buffer"] += 1
            continue
        crop = read_crop(row, used["hashes"], audit)
        if crop is None:
            continue
        image, pixel_hash = crop
        record = crop_record(split, row, pixel_hash)
        save_crop(image, record)
        accepted.append(record)
        class_counts[label] += 1
        used["hashes"].add(pixel_hash)
        used["ids"].add(source_id)
        used["centers"].add(centered)
        used["locations"].add(location)
    audit["accepted"] = len(accepted)
    return accepted


def count_by_source(rows):
    counts = {}
    for row in rows:
        counts.setdefault(row["source"], Counter())[row["label"]] += 1
    return counts


def load_crop_labels(path):
    labels = {}
    for row in read_csv(path):
        source_id, label = row["image_id"], row["label"]
        codes = {int(code) for code in row["clc_codes"].split("|") if code}
        if source_id in labels:
            raise ValueError(f"Repeated source ID: {source_id}")
        if label not in CODES or not codes or not codes.issubset(CODES[label]):
            raise ValueError(f"Invalid CORINE mapping: {row}")
        if not MIN_COVERAGE <= float(row["coverage"]) <= 1:
            raise ValueError(f"Invalid crop coverage: {row}")
        labels[source_id] = (label, row["coverage"], row["clc_codes"])
    return labels


def audit_sample(split, rows):
    """Показываем до восьми случайных снимков на класс и долю покрытия."""
    folder = SPLITS.parent
    labels = sorted({row["label"] for row in rows})
    canvas = Image.new("RGB", (1260, 140 * len(labels) + 78), "white")
    draw = ImageDraw.Draw(canvas)
    title = (
        f"BigEarthNet v2 RGB   /   {split}   /   "
        f"CORINE 2018 coverage   /   random sample, seed {SEED}"
    )
    draw.text((12, 8), title, fill="#243650", font_size=21)
    rng = random.Random(SEED)
    sample = []
    for i, label in enumerate(labels):
        y = i * 140 + 45
        draw.text((12, y + 52), label, fill="#243650", font_size=16)
        group = [r for r in rows if r["label"] == label]
        for j, row in enumerate(rng.sample(group, min(len(group), 8))):
            x = 210 + 130 * j
            with Image.open(DATA / row["file"]) as image:
                canvas.paste(image.resize((116, 116), Image.Resampling.NEAREST), (x, y))
            number = f"{i + 1}.{j + 1}"
            caption = f"{number}   {float(row['coverage']):.1%}"
            draw.text((x + 58, y + 125), caption, fill="#243650", font_size=13, anchor="mm")
            sample.append(
                {
                    "split": split,
                    "number": number,
                    "label": label,
                    "file": row["file"],
                    "coverage": row["coverage"],
                }
            )
    notice = (
        "Contains modified Copernicus Sentinel data (2017) | "
        "BigEarthNet v2 / timm | CDLA-Permissive-1.0"
    )
    draw.text((12, canvas.height - 22), notice, font_size=14, fill="#345370")
    canvas.save(folder / f"audit_{split}.png")
    return sample


def split_eurosat():
    train = euro_rows("train")
    original_val = euro_rows("val")
    # Половина прежней валидации служит новым тестом. Обучающая часть прежняя.
    validation, test = train_test_split(
        original_val,
        test_size=0.5,
        stratify=[row["label"] for row in original_val],
        random_state=SEED,
    )
    validation.sort(key=lambda row: row["file"])
    test.sort(key=lambda row: row["file"])
    return train, validation, test


def make_exclusions(eurosat):
    euro_hashes = {row["rgb_sha256"] for row in eurosat}
    if len(euro_hashes) != len(eurosat):
        raise ValueError("EuroSAT contains duplicate decoded pixel hashes")
    legacy = read_csv(LEGACY_MANIFEST)
    used = {
        "hashes": euro_hashes | {row["rgb_sha256"] for row in legacy},
        "ids": {row["source_id"] for row in legacy},
        "centers": set(),
        "locations": set(),
    }
    excluded = [
        (float(row["latitude"]), float(row["longitude"]))
        for row in legacy
        if row["latitude"] and row["longitude"]
    ]
    return excluded, used


def select_bigearthnet(crop_labels, excluded, used):
    ben = {}
    audit = {split: Counter() for split in SHARDS}
    shards = {}
    for split in SHARDS:
        candidates = load_candidates(split, shards, crop_labels, audit[split])
        ben[split] = choose_crops(split, candidates, excluded, used, audit[split])
        excluded.extend((r["latitude"], r["longitude"]) for r in ben[split])
        if not ben[split]:
            raise ValueError(f"No usable BigEarthNet crops in official {split} split")
        print(f"BigEarthNet {split}: {dict(Counter(r['label'] for r in ben[split]))}", flush=True)
    return ben, shards, audit


def write_metadata(shards, audit, counts):
    metadata = {
        "seed": SEED,
        "bigearthnet_revision": REVISION,
        "bigearthnet_shards": shards,
        "class_caps": CAPS,
        "crop_labels_sha256": sha256_file(LABELS_FILE),
        "crop_box": BOX,
        "months": [4, 5, 6, 7, 8, 9, 10],
        "bright_filter": "exclude >10% of crop pixels with all RGB channels >215",
        "buffer_km": RADIUS_KM,
        "selection_order": list(SHARDS),
        "legacy_manifest_sha256": sha256_file(LEGACY_MANIFEST),
        "original_eurosat_sha256": {
            s: sha256_file(ORIGINAL / f"{s}.csv") for s in ("train", "val")
        },
        "bigearthnet_audit": audit,
        "counts": counts,
    }
    (SPLITS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_splits(class_file, control_train, mixed_train, validation, test):
    counts = {}
    # Контроль и смесь используют один и тот же тест и одну валидацию.
    for arm, training in (("control", control_train), ("mixed", mixed_train)):
        root = SPLITS / arm
        root.mkdir(exist_ok=True, parents=True)
        (root / "class_to_idx.json").write_bytes(class_file.read_bytes())
        tables = {"train": training, "val": validation, "test": test}
        for split, rows in tables.items():
            write_csv(root / f"{split}.csv", rows)
        counts[arm] = {split: count_by_source(rows) for split, rows in tables.items()}
    return counts


def write_audit(ben):
    with (SPLITS.parent / "audit.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["split", "number", "label", "file", "coverage"], lineterminator="\n"
        )
        writer.writeheader()
        for split, source in [("train", "train"), ("val", "validation"), ("test", "test")]:
            writer.writerows(audit_sample(split, ben[source]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    class_file = ORIGINAL / "class_to_idx.json"
    classes = json.loads(class_file.read_text())
    if not set(CODES).issubset(classes):
        raise ValueError("The CORINE mapping uses an unknown EuroSAT class")
    crop_labels = load_crop_labels(LABELS_FILE)

    euro_train, euro_val, euro_test = split_eurosat()
    excluded, used = make_exclusions(euro_train + euro_val + euro_test)
    ben, shards, audit = select_bigearthnet(crop_labels, excluded, used)

    mixed_train = euro_train + ben["train"]
    validation = euro_val + ben["validation"]
    test = euro_test + ben["test"]
    counts = write_splits(class_file, euro_train, mixed_train, validation, test)
    write_metadata(shards, audit, counts)
    write_audit(ben)
    print(f"Train: {len(euro_train)} control, {len(mixed_train)} mixed")
    print(f"Shared validation: {len(validation)}. Shared test: {len(test)}.")


if __name__ == "__main__":
    main()
