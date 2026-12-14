"""Просмотр фрагментов BigEarthNet и проверка внешней тестовой выборки."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

REVIEWED = {"ai_reviewed", "human_reviewed"}
TEST = Path("data/test")
CANDIDATES = Path("data/candidates")
SPLITS = Path("data/splits")
REVISION = "edb997737d3888abe5257c71d8e4fabc3c8ec34d"
REPO = "https://huggingface.co/datasets/timm/bigearthnet-v2-rgb"
BOX = (28, 28, 92, 92)
# По этим тегам ищем кандидатов. Итоговые метки берём из манифеста.
SEARCH = {
    "fields": {"arable_land"},
    "forest": {"coniferous_forest", "broad_leaved_forest", "mixed_forest"},
    "grass": {"natural_grassland_sparse_vegetation"},
    "industry": {"industrial_commercial_units"},
    "pastures": {"pastures"},
    "orchards": {"permanent_crops"},
    "urban": {"urban_fabric"},
    "water": {"marine_waters", "inland_waters"},
}


def distance_km(a, b):
    lat = math.radians(a["lat"])
    return 111 * math.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * math.cos(lat))


def building_score(row, group):
    # Яркие крыши помогают найти промзоны, частые перепады яркости — застройку.
    with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
        gray = np.asarray(im.crop(BOX).convert("L"), dtype=float)
    if group == "industry":
        return np.mean(gray > 195)
    return np.mean(np.abs(np.diff(gray))) + np.mean(np.abs(np.diff(gray.T)))


def source_rows():
    import pyarrow.parquet as pq

    for shard in (1, 3):
        path = Path(f"data/test-{shard:05}.parquet")
        if not path.exists():
            temporary = path.with_suffix(".part")
            urlretrieve(f"{REPO}/resolve/{REVISION}/data/{path.stem}-of-00004.parquet", temporary)
            temporary.replace(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100):
            for row in batch.to_pylist():
                row["shard"] = shard
                yield row


def choose_candidates(rows, group, terms):
    matches = [row for row in rows if terms.intersection(row["label_names"])]
    if group in ("industry", "urban"):
        matches.sort(key=lambda row: building_score(row, group), reverse=True)
    else:
        matches.sort(key=lambda row: len(row["label_names"]))

    chosen = []
    for row in matches:
        if all(distance_km(row, other) > 4 for other in chosen):
            chosen.append(row)
        if len(chosen) == 60:
            break
    return chosen


def save_candidate_sheet(group, start, rows):
    sheet = Image.new("RGB", (4 * 266, 5 * 158), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        key = f"{group}{start + i:02}"
        raw = row["image"]["bytes"]
        (CANDIDATES / f"{key}.jpg").write_bytes(raw)
        meta = {key: value for key, value in row.items() if key != "image"}
        (CANDIDATES / f"{key}.json").write_text(json.dumps(meta, default=str))
        with Image.open(io.BytesIO(raw)) as image:
            x, y = (i % 4) * 266, (i // 4) * 158
            sheet.paste(image, (x, y + 4))
            enlarged = image.crop(BOX).resize((128, 128), Image.Resampling.NEAREST)
            sheet.paste(enlarged, (x + 124, y))
        title = f"{key}  {row['country']}  {len(row['label_names'])} tags"
        draw.text((x, y + 130), title, fill="black", font_size=14)
    sheet.save(CANDIDATES / f"{group}-{start}.png")


def candidates():
    rows = list(source_rows())
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    random.Random(42).shuffle(rows)
    for group, terms in SEARCH.items():
        chosen = choose_candidates(rows, group, terms)
        for start in range(0, len(chosen), 20):
            save_candidate_sheet(group, start, chosen[start : start + 20])


def read_test_manifest(manifest, class_to_idx):
    if not manifest.is_file():
        raise ValueError(f"{manifest} is missing. Use --val-only to evaluate EuroSAT.")
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"file", "label", "review_status", "rgb_sha256"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{manifest} lacks columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) < 50 or {row["label"] for row in rows} != set(class_to_idx):
        raise ValueError("The reviewed test needs at least 50 images across all ten classes")
    return rows


def verified_pixel_digest(path, row):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (64, 64):
            raise ValueError(f"{row['file']} must be a 64 by 64 RGB image")
        pixel_digest = hashlib.sha256(image.tobytes()).digest()
    if pixel_digest.hex() != row["rgb_sha256"]:
        raise ValueError(f"{row['file']} changed since annotation")
    return pixel_digest


def test_images_digest(root, rows):
    eurosat = set((SPLITS / "pixel_hashes.txt").read_text().splitlines())
    seen_pixels = set()
    seen_paths = set()
    image_digest = hashlib.sha256()
    for row in rows:
        path = (root / row["file"]).resolve()
        if row["review_status"] not in REVIEWED:
            raise ValueError(f"{row['file']} has no accepted visual review status")
        if not path.is_relative_to(root.resolve()) or path in seen_paths:
            raise ValueError(f"Invalid or duplicate test path {row['file']}")
        pixel_digest = verified_pixel_digest(path, row)
        if pixel_digest.hex() in eurosat:
            raise ValueError(f"{row['file']} duplicates a EuroSAT image")
        if pixel_digest in seen_pixels:
            raise ValueError(f"{row['file']} duplicates the pixels of another test image")
        seen_paths.add(path)
        seen_pixels.add(pixel_digest)
        # Общий хеш зависит и от пикселей, и от порядка строк в манифесте.
        image_digest.update(pixel_digest)
    return image_digest.hexdigest()


def read_reviewed_test(root, class_to_idx):
    """Проверяем состав внешнего теста перед оценкой модели."""
    manifest = root / "manifest.csv"
    rows = read_test_manifest(manifest, class_to_idx)
    images_digest = test_images_digest(root, rows)
    identity = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "images_sha256": images_digest,
    }
    return rows, identity


def save_crop(image, row, path):
    if hashlib.sha256(image.tobytes()).hexdigest() != row["rgb_sha256"]:
        raise ValueError(f"Incorrect source pixels for {path}")
    metadata = PngImagePlugin.PngInfo()
    year = row["acquisition_date"][:4]
    notice = f"Contains modified Copernicus Sentinel data {year}. Cropped and relabelled."
    if row.get("candidate"):
        notice += " BigEarthNet v2 RGB / timm, CORINE Land Cover 2018, CDLA-Permissive-1.0."
    metadata.add_text("Description", notice)
    metadata.add_text("Source", row["source_url"])
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path, pnginfo=metadata)


def restore_bigearthnet():
    with (TEST / "manifest.csv").open(newline="", encoding="utf-8") as file:
        pending = {row["source_id"]: row for row in csv.DictReader(file) if row["candidate"]}
    for src in source_rows():
        row = pending.pop(src["image_id"], None)
        if row:
            with Image.open(io.BytesIO(src["image"]["bytes"])) as image:
                crop = image.crop(json.loads(row["crop_box"]))
                save_crop(crop, row, TEST / row["file"])
    if pending:
        raise ValueError(f"Missing BigEarthNet images: {sorted(pending)}")


def contact_sheet(rows, classes):
    sheet = Image.new("RGB", (1510, len(classes) * 157 + 48), "white")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(classes):
        y = 157 * i
        draw.text((10, y + 48), label, fill="#192d48", font_size=16)
        images = [row for row in rows if row["label"] == label]
        for j, row in enumerate(images):
            x = 201 + 130 * j
            with Image.open(TEST / row["file"]) as image:
                sheet.paste(image.resize((124, 124), Image.Resampling.NEAREST), (x, y + 3))
            draw.text(
                (x + 62, y + 138), Path(row["file"]).stem, fill="#192d48", font_size=16, anchor="mm"
            )
    credit = (
        "Contains modified Copernicus Sentinel data 2017-2018, 2025 | "
        "BigEarthNet v2 RGB, CORINE 2018 | IDs in data/test/manifest.csv"
    )
    draw.text((10, sheet.height - 32), credit, fill="#192d48", font_size=17)
    path = Path("results/figures/test.png")
    path.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates", action="store_true", help="Download two test shards and preview crops"
    )
    parser.add_argument(
        "--restore", action="store_true", help="Recreate reviewed BigEarthNet PNGs by source ID"
    )
    args = parser.parse_args()
    if args.candidates:
        candidates()
        if not args.restore:
            return
    if args.restore:
        restore_bigearthnet()
    classes = json.loads((SPLITS / "class_to_idx.json").read_text())
    rows, identity = read_reviewed_test(TEST, classes)
    counts = Counter(row["label"] for row in rows)
    if set(counts.values()) != {10}:
        raise ValueError(f"Expected ten crops per class, got {counts}")
    contact_sheet(rows, sorted(classes, key=classes.get))
    print("Verified 100 unique reviewed crops, no exact EuroSAT matches.", identity)


if __name__ == "__main__":
    main()
