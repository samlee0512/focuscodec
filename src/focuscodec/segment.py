"""Person masks from a segmentation model: torchvision's DeepLabV3 (baseline) or our U-Net."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large

from focuscodec.unet import UNet

PERSON = 15  # "person" in the 21 VOC classes DeepLabV3 predicts
MEAN = (0.485, 0.456, 0.406)  # ImageNet normalisation both models expect
STD = (0.229, 0.224, 0.225)
UNET_SHORT_SIDE = 320  # the U-Net was trained on images with a 320 px shorter side


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Segmenter:
    """A loaded person-segmentation model. Call it on RGB frames to get person masks.

    name: "deeplab" (torchvision DeepLabV3-MobileNetV3, runs at full resolution) or
          "unet" (our U-Net; needs `weights`, runs at a 320 px shorter side).
    """

    def __init__(self, name: str = "deeplab", weights: str | Path | None = None, device: str | None = None):
        if device is None:
            device = pick_device()
        self.name = name
        self.device = device

        if name == "deeplab":
            model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
        elif name == "unet":
            if weights is None:
                raise ValueError("the U-Net needs a weights file (train it with scripts/train_unet.py)")
            model = UNet(pretrained=False)  # the trained weights below replace the ImageNet ones
            state = torch.load(weights, map_location="cpu")
            model.load_state_dict(state)
        else:
            raise ValueError(f"unknown segmenter {name!r}; use 'deeplab' or 'unet'")
        model = model.eval()  # inference behaviour for batch norm and dropout
        self.model = model.to(device)

        # Shape (1, 3, 1, 1) so they broadcast over (batch, channel, height, width).
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def __call__(self, rgb: np.ndarray, batch: int = 8) -> np.ndarray:
        """(N, H, W, 3) uint8 RGB frames -> (N, H, W) bool person masks at full resolution."""
        masks = []
        with torch.inference_mode():
            for start in range(0, len(rgb), batch):
                frames = torch.tensor(rgb[start:start + batch])  # (B, H, W, 3) uint8
                frames = frames.to(self.device)
                frames = frames.permute(0, 3, 1, 2)              # (B, 3, H, W): channels first
                frames = frames.float() / 255                    # 0..255 -> 0..1
                frames = (frames - self.mean) / self.std         # ImageNet normalisation

                if self.name == "deeplab":
                    is_person = self._deeplab(frames)
                else:
                    is_person = self._unet(frames)
                masks.append(is_person.cpu().numpy())
        return np.concatenate(masks)

    def _deeplab(self, frames: torch.Tensor) -> torch.Tensor:
        scores = self.model(frames)["out"]  # (B, 21, H, W): a score per class
        labels = scores.argmax(dim=1)       # (B, H, W): best class per pixel
        return labels == PERSON

    def _unet(self, frames: torch.Tensor) -> torch.Tensor:
        # Shrink to the size the U-Net was trained at, then scale its answer back up.
        height, width = frames.shape[-2:]
        scale = UNET_SHORT_SIDE / min(height, width)
        small_size = (round(height * scale), round(width * scale))
        small = F.interpolate(frames, size=small_size, mode="bilinear", align_corners=False)

        logits = self.model(small)  # (B, 1, h, w)
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return logits[:, 0] > 0     # (B, H, W): logit > 0 means person


def person_masks(rgb: np.ndarray, batch: int = 8, device: str | None = None) -> np.ndarray:
    """DeepLabV3 person masks: (N, H, W, 3) uint8 RGB frames -> (N, H, W) bool."""
    segmenter = Segmenter("deeplab", device=device)
    return segmenter(rgb, batch)
