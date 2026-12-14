"""Расчёт меток фрагментов BigEarthNet по картам земного покрова."""

import csv
import hashlib
import io
import subprocess
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from prepare_test import BOX, REPO, REVISION

SHARDS = {
    "test": ("test-00002-of-00004",),
    "validation": ("validation-00000-of-00004",),
    "train": ("train-00000-of-00008", "train-00004-of-00008"),
}
MAPS = Path("data/Reference_Maps.tar.zst")
URL = "https://zenodo.org/records/10891137/files/Reference_Maps.tar.zst?download=1"
MD5 = "95d85a222fa983faddcac51a19f28917"
OUTPUT = Path("mixed/crop_labels.csv")
MIN_COVERAGE = 0.80

# Коды CORINE третьего уровня из таблицы 1 руководства BigEarthNet v2.
# Код 122 пропущен, поскольку он объединяет автомобильные и железные дороги.
CODES = {
    "AnnualCrop": (211, 212, 213),
    "Forest": (311, 312, 313),
    "HerbaceousVegetation": (321,),
    "Industrial": (121,),
    "Pasture": (231,),
    "PermanentCrop": (221, 222, 223),
    "Residential": (111, 112),
    "River": (511,),
    "SeaLake": (512, 523),
}


def source_shard(shard):
    path = Path("data") / f"{shard}.parquet"
    url = f"{REPO}/resolve/{REVISION}/data/{path.name}"
    if not path.exists():
        print(f"Downloading {url}", flush=True)
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(".part")
        urlretrieve(url, temporary)
        temporary.replace(path)
    return path, url


def crop_label(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.size != (120, 120):
            raise ValueError(f"Unexpected reference map size {image.size}")
        pixels = np.asarray(image.crop(BOX))
    counts = np.bincount(pixels.ravel(), minlength=1000)
    for label, codes in CODES.items():
        coverage = sum(int(counts[c]) for c in codes) / pixels.size
        # Долю считаем от всего фрагмента, включая пиксели без подходящего кода.
        if coverage >= MIN_COVERAGE:
            return label, coverage, "|".join(str(c) for c in codes if counts[c])
    return None


def extract_labels(wanted):
    labels = {}
    # Читаем TIFF из потока, чтобы не распаковывать весь архив на диск.
    with subprocess.Popen(["zstd", "-dc", MAPS.resolve()], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024 * 1024) as archive:
            for member in archive:
                if not member.name.endswith("_reference_map.tif"):
                    continue
                key = member.name.rsplit("/", 1)[-1].removesuffix("_reference_map.tif")
                if key in wanted:
                    label = crop_label(archive.extractfile(member).read())
                    if label:
                        labels[key] = label
                    wanted.remove(key)
                archive.members.clear()
        proc.stdout.read()
        if proc.wait():
            raise RuntimeError("Reference map decompression failed")
    if wanted:
        raise ValueError(f"Missing maps for {len(wanted)} images")
    return labels


def verify_reference_maps():
    if not MAPS.is_file():
        temp = MAPS.with_suffix(".part")
        urlretrieve(URL, temp)
        temp.replace(MAPS)
    with MAPS.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError(f"{MAPS} does not match the Zenodo checksum")


def write_labels(labels):
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["image_id", "label", "coverage", "clc_codes"])
        for key in sorted(labels):
            writer.writerow([key, *labels[key]])


def main():
    wanted = set()
    for group in SHARDS.values():
        for shard in group:
            path, _ = source_shard(shard)
            ids = pq.read_table(path, columns=["image_id"])["image_id"]
            wanted.update(ids.to_pylist())
    verify_reference_maps()
    print(f"Reading reference maps for {len(wanted)} images", flush=True)
    labels = extract_labels(wanted)
    write_labels(labels)
    print(f"{len(labels)} crops passed the 80% coverage threshold")


if __name__ == "__main__":
    main()
