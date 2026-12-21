"""Compare the segmenters: accuracy on held-out COCO images and speed on 720p video.

Accuracy: person IoU and Dice of DeepLabV3 and the U-Net on the held-out test set
(<data>/val from fetch_coco_person.py, COCO val2017, never used in training),
counted over all test pixels together.
Speed: frames per second on the first --frames frames of a 720p clip, model already
loaded, after one warm-up batch.

Writes results/seg_compare.csv (one row per model).

Usage: python scripts/bench_seg.py [--data data/coco_person] [--weights data/weights/unet.pt]
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from focuscodec.segment import Segmenter
from focuscodec.video_io import read_rgb, y4m_info, y4m_to_yuv


def accuracy(segmenter: Segmenter, folder: Path) -> tuple[float, float, int]:
    """(IoU, Dice, number of images) of the person class on every test image in `folder`."""
    intersection = 0
    union = 0
    predicted_total = 0
    truth_total = 0
    image_paths = sorted((folder / "images").glob("*.jpg"))
    for image_path in image_paths:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        truth = np.asarray(Image.open(folder / "masks" / f"{image_path.stem}.png")) > 127

        frames = image[np.newaxis]  # a batch of one: (1, H, W, 3)
        predicted = segmenter(frames)[0]

        intersection += (predicted & truth).sum()
        union += (predicted | truth).sum()
        predicted_total += predicted.sum()
        truth_total += truth.sum()

    iou = intersection / union
    dice = 2 * intersection / (predicted_total + truth_total)
    return float(iou), float(dice), len(image_paths)


def frames_per_second(segmenter: Segmenter, rgb: np.ndarray, batch: int) -> float:
    segmenter(rgb[:batch], batch)  # warm-up: the first batch includes one-off setup costs
    if segmenter.device == "mps":
        torch.mps.synchronize()
    start = time.time()
    segmenter(rgb, batch)  # returns numpy masks, so the GPU work is finished when it returns
    seconds = time.time() - start
    return len(rgb) / seconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/coco_person"))
    ap.add_argument("--weights", type=Path, default=Path("data/weights/unet.pt"))
    ap.add_argument("--clip", type=Path, default=Path("data/videos/FourPeople_1280x720_60.y4m"))
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    width, height, _fps = y4m_info(args.clip)
    work = Path("data/work") / args.clip.stem
    work.mkdir(parents=True, exist_ok=True)
    src = work / "src.yuv"
    y4m_to_yuv(args.clip, src, args.frames)
    rgb = read_rgb(src, width, height)

    segmenters = [
        Segmenter("deeplab"),
        Segmenter("unet", weights=args.weights),
    ]
    rows = []
    for segmenter in segmenters:
        iou, dice, n_images = accuracy(segmenter, args.data / "val")
        fps = frames_per_second(segmenter, rgb, args.batch)
        row = {
            "model": segmenter.name,
            "test_images": n_images,
            "test_iou": round(iou, 4),
            "test_dice": round(dice, 4),
            "fps_720p": round(fps, 1),
            "device": segmenter.device,
        }
        rows.append(row)
        print(f"{segmenter.name:8s} IoU {iou:.4f}  Dice {dice:.4f}  ({n_images} test images)  "
              f"{fps:.1f} frames/s at {width}x{height} on {segmenter.device}", flush=True)

    with open(Path("results") / "seg_compare.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
