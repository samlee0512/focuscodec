"""Download COCO-2017 images that contain people, with a binary person mask for each.

Only the chosen images are downloaded (via each image's `coco_url`), not the full 18 GB set.
An image is kept if people cover at least --min-area of it, since video calls show people
large in the frame. Each image is resized so its shorter side is --short-side pixels.

Output: <out>/<split>/images/<id>.jpg and <out>/<split>/masks/<id>.png (255 = person).
A rerun skips images that are already there.

Usage: python scripts/fetch_coco_person.py --split train --count 9000
       python scripts/fetch_coco_person.py --split val --count 1000   # held-out test set
"""
from __future__ import annotations

import argparse
import io
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_DIR = Path("data/coco")


def annotation_file(split: str) -> Path:
    """Path to instances_<split>2017.json, downloading the annotation zip (241 MB) if needed."""
    json_path = COCO_DIR / f"instances_{split}2017.json"
    if json_path.exists():
        return json_path

    COCO_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = COCO_DIR / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print("downloading COCO annotations (241 MB) ...", flush=True)
        urllib.request.urlretrieve(ANNOTATIONS_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read(f"annotations/instances_{split}2017.json")
    json_path.write_bytes(data)
    return json_path


def choose_images(coco: COCO, count: int, min_area: float, seed: int) -> list[int]:
    """Random image ids where people cover at least `min_area` of the image."""
    person = coco.getCatIds(catNms=["person"])
    chosen = []
    for image_id in sorted(coco.getImgIds(catIds=person)):
        info = coco.loadImgs(image_id)[0]
        ann_ids = coco.getAnnIds(imgIds=image_id, catIds=person, iscrowd=None)
        person_area = 0
        for ann in coco.loadAnns(ann_ids):
            person_area += ann["area"]
        share = person_area / (info["width"] * info["height"])
        if share >= min_area:
            chosen.append(image_id)

    print(f"{len(chosen)} images with people covering >= {min_area:.0%}", flush=True)
    rng = random.Random(seed)
    rng.shuffle(chosen)
    return chosen[:count]


def person_mask(coco: COCO, image_id: int) -> np.ndarray:
    """(H, W) uint8 mask: 1 where any person annotation (crowds included) covers the pixel."""
    info = coco.loadImgs(image_id)[0]
    mask = np.zeros((info["height"], info["width"]), dtype=np.uint8)
    person = coco.getCatIds(catNms=["person"])
    ann_ids = coco.getAnnIds(imgIds=image_id, catIds=person, iscrowd=None)
    for ann in coco.loadAnns(ann_ids):
        one_person = coco.annToMask(ann)
        mask = np.maximum(mask, one_person)
    return mask


def fetch_one(coco: COCO, image_id: int, out: Path, short_side: int) -> bool:
    """Download, resize and save one image and its mask. Returns False if the download failed."""
    image_path = out / "images" / f"{image_id}.jpg"
    mask_path = out / "masks" / f"{image_id}.png"
    if image_path.exists() and mask_path.exists():
        return True

    url = coco.loadImgs(image_id)[0]["coco_url"]
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
    except OSError as error:
        print(f"  failed {image_id}: {error}", flush=True)
        return False
    image = Image.open(io.BytesIO(data))
    image = image.convert("RGB")
    mask = Image.fromarray(person_mask(coco, image_id) * 255)

    scale = short_side / min(image.size)
    new_size = (round(image.width * scale), round(image.height * scale))
    image = image.resize(new_size, Image.Resampling.BILINEAR)
    mask = mask.resize(new_size, Image.Resampling.NEAREST)  # nearest keeps the mask binary

    image.save(image_path, quality=90)
    mask.save(mask_path)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--count", type=int, default=9000)
    ap.add_argument("--out", type=Path, default=Path("data/coco_person"))
    ap.add_argument("--min-area", type=float, default=0.05)
    ap.add_argument("--short-side", type=int, default=320)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = args.out / args.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    coco = COCO(annotation_file(args.split))
    image_ids = choose_images(coco, args.count, args.min_area, args.seed)

    # Downloads wait on the network, so run many at once.
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for image_id in image_ids:
            futures.append(pool.submit(fetch_one, coco, image_id, out, args.short_side))
        for future in as_completed(futures):
            if future.result():
                done += 1
            else:
                failed += 1
            if (done + failed) % 500 == 0:
                print(f"  {done + failed}/{len(image_ids)}", flush=True)
    print(f"{args.split}: {done} images in {out}, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
