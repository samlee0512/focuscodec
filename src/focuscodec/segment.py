"""Person masks from torchvision's DeepLabV3-MobileNetV3 (COCO images, Pascal VOC labels)."""
from __future__ import annotations

import numpy as np
import torch
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large

PERSON = 15  # "person" in the 21 VOC classes
MEAN = (0.485, 0.456, 0.406)  # ImageNet normalisation the weights expect
STD = (0.229, 0.224, 0.225)


def person_masks(rgb: np.ndarray, batch: int = 8, device: str | None = None) -> np.ndarray:
    """(N, H, W, 3) uint8 RGB frames -> (N, H, W) bool person masks at full resolution."""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    model = deeplabv3_mobilenet_v3_large(weights=weights)
    model = model.eval()  # inference behaviour for batch norm and dropout
    model = model.to(device)

    # Shape (1, 3, 1, 1) so they broadcast over (batch, channel, height, width).
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    masks = []
    with torch.inference_mode():
        for start in range(0, len(rgb), batch):
            frames = torch.tensor(rgb[start:start + batch])  # (B, H, W, 3) uint8
            frames = frames.to(device)
            frames = frames.permute(0, 3, 1, 2)              # (B, 3, H, W): channels first
            frames = frames.float() / 255                    # 0..255 -> 0..1
            frames = (frames - mean) / std                   # ImageNet normalisation
            scores = model(frames)["out"]                    # (B, 21, H, W): a score per class
            labels = scores.argmax(dim=1)                    # (B, H, W): best class per pixel
            is_person = labels == PERSON
            masks.append(is_person.cpu().numpy())
    return np.concatenate(masks)
