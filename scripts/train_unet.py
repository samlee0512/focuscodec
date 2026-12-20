"""Train the U-Net person segmenter on the COCO person subset from fetch_coco_person.py.

The images in <data>/train are split 90/10 into training and validation (fixed seed).
Loss: BCE + Dice. After each epoch the model is scored with IoU on the validation images,
and the weights of the best epoch are saved to --out. The held-out test set
(<data>/val, from COCO val2017) is not touched here.

Writes --out (the best state_dict) and a per-epoch log next to it (<out>.csv).

Usage: python scripts/train_unet.py --data data/coco_person --epochs 15 --out data/weights/unet.pt
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from focuscodec.segment import MEAN, STD
from focuscodec.unet import UNet


class PersonDataset(Dataset):
    """COCO person images and masks, cropped to `crop` x `crop` squares."""

    def __init__(self, folder: Path, ids: list[str], crop: int, train: bool):
        self.folder = folder
        self.ids = ids
        self.crop = crop
        self.train = train  # random crop + flip when training, centre crop when validating

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = self.ids[index]
        image = Image.open(self.folder / "images" / f"{image_id}.jpg").convert("RGB")
        mask = Image.open(self.folder / "masks" / f"{image_id}.png")
        image = np.asarray(image)    # (H, W, 3) uint8
        mask = np.asarray(mask) > 127  # (H, W) bool

        # Crop a square. The shorter side is already `crop` pixels, so it always fits.
        height, width = mask.shape
        if self.train:
            top = random.randint(0, height - self.crop)
            left = random.randint(0, width - self.crop)
        else:
            top = (height - self.crop) // 2
            left = (width - self.crop) // 2
        image = image[top:top + self.crop, left:left + self.crop]
        mask = mask[top:top + self.crop, left:left + self.crop]

        if self.train and random.random() < 0.5:
            image = image[:, ::-1]  # mirror left-right
            mask = mask[:, ::-1]

        image = torch.tensor(np.ascontiguousarray(image))
        image = image.permute(2, 0, 1)  # (3, H, W): channels first
        image = image.float() / 255
        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        image = (image - mean) / std

        mask = torch.tensor(np.ascontiguousarray(mask))
        mask = mask.float().unsqueeze(0)  # (1, H, W), 1.0 = person
        return image, mask


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - soft Dice per image, averaged; the +1 keeps images with no person from dividing by 0."""
    prob = torch.sigmoid(logits)
    overlap = (prob * target).sum(dim=(1, 2, 3))
    total = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * overlap + 1) / (total + 1)
    return 1 - dice.mean()


def split_ids(folder: Path, val_share: float, seed: int) -> tuple[list[str], list[str]]:
    """Image ids in `folder`, shuffled with a fixed seed, split into (train, val)."""
    ids = []
    for path in sorted((folder / "images").glob("*.jpg")):
        ids.append(path.stem)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = round(len(ids) * val_share)
    return ids[n_val:], ids[:n_val]


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = F.binary_cross_entropy_with_logits(logits, masks) + dice_loss(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


def validate(model, loader, device) -> float:
    """IoU of the person class over the whole validation set (logit > 0 means person)."""
    model.eval()
    intersection = 0
    union = 0
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device) > 0.5
            predicted = model(images) > 0
            intersection += (predicted & masks).sum().item()
            union += (predicted | masks).sum().item()
    return intersection / union


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/coco_person"))
    ap.add_argument("--out", type=Path, default=Path("data/weights/unet.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()

    folder = args.data / "train"
    train_ids, val_ids = split_ids(folder, val_share=0.1, seed=args.seed)
    train_set = PersonDataset(folder, train_ids, args.crop, train=True)
    val_set = PersonDataset(folder, val_ids, args.crop, train=False)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch, num_workers=args.workers)
    print(f"{len(train_set)} train / {len(val_set)} val images, device {device}", flush=True)

    model = UNet(pretrained=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Lower the learning rate smoothly to ~0 over the run (cosine curve).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".csv")
    log_rows = []
    best_iou = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_iou = validate(model, val_loader, device)
        scheduler.step()
        seconds = time.time() - start

        is_best = val_iou > best_iou
        if is_best:
            best_iou = val_iou
            torch.save(model.state_dict(), args.out)

        log_rows.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                         "val_iou": round(val_iou, 4), "seconds": round(seconds, 1)})
        with open(log_path, "w", newline="") as f:  # rewrite each epoch so a crash keeps the log
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            writer.writeheader()
            writer.writerows(log_rows)

        marker = "  * best, saved" if is_best else ""
        print(f"epoch {epoch:2d}: loss {train_loss:.4f}  val IoU {val_iou:.4f}  {seconds:.0f}s{marker}", flush=True)

    print(f"best val IoU {best_iou:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
