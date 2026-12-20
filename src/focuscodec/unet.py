"""U-Net for person segmentation: an ImageNet ResNet-18 encoder and a decoder with skip connections.

Encoder (ResNet-18)                      Decoder
  stem    64 ch, 1/2  ───── skip ─────►  up1  -> 32 ch, 1/2
  layer1  64 ch, 1/4  ───── skip ─────►  up2  -> 64 ch, 1/4
  layer2 128 ch, 1/8  ───── skip ─────►  up3  -> 128 ch, 1/8
  layer3 256 ch, 1/16 ───── skip ─────►  up4  -> 256 ch, 1/16
  layer4 512 ch, 1/32 ──────────────────► (bottom of the U)
Then the output is upsampled to the input size and turned into one logit per pixel.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution (same size), batch norm, ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    """Upsample to the skip's size, join the skip connection, then two 3x3 convs."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = conv_bn_relu(in_channels + skip_channels, out_channels)
        self.conv2 = conv_bn_relu(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Resizing to the skip's exact size (not just x2) also handles odd input sizes.
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)  # stack channels: coarse meaning + fine detail
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNet(nn.Module):
    """(B, 3, H, W) ImageNet-normalised images -> (B, 1, H, W) person logits."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None
        encoder = resnet18(weights=weights)

        # Reuse the ResNet layers; its pooling and classifier head are not needed.
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.up4 = DecoderBlock(512, 256, 256)
        self.up3 = DecoderBlock(256, 128, 128)
        self.up2 = DecoderBlock(128, 64, 64)
        self.up1 = DecoderBlock(64, 64, 32)
        self.head = nn.Sequential(
            conv_bn_relu(32, 16),
            nn.Conv2d(16, 1, kernel_size=1),  # one logit per pixel: > 0 means person
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        # Encoder: the image gets smaller and the features get deeper.
        s0 = self.stem(x)                   # 1/2
        pooled = self.pool(s0)              # 1/4
        s1 = self.layer1(pooled)            # 1/4
        s2 = self.layer2(s1)                # 1/8
        s3 = self.layer3(s2)                # 1/16
        bottom = self.layer4(s3)            # 1/32

        # Decoder: back up, one skip connection per level.
        x = self.up4(bottom, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)

        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(x)
