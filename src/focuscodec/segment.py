"""Person masks from torchvision's DeepLabV3-MobileNetV3 (COCO images, Pascal VOC labels)."""
from __future__ import annotations

import numpy as np
import torch
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large

PERSON = 15  # "person" in the 21 VOC classes
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet normalisation the weights expect


def person_masks(rgb: np.ndarray, batch: int = 8, device: str | None = None) -> np.ndarray:
    """(N, H, W, 3) uint8 RGB frames -> (N, H, W) bool person masks at full resolution."""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT).eval().to(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for i in range(0, len(rgb), batch):
            x = torch.tensor(rgb[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 255
            out.append((model((x - mean) / std)["out"].argmax(1) == PERSON).cpu().numpy())
    return np.concatenate(out)
