"""Models, from the course material up to the project's main model.

  mlp                    Lab 6-7 MLP (two hidden layers) applied to every pixel.
                         A 1x1 convolution is exactly a fully-connected layer
                         shared across pixels, so this is the lab's nn.Sequential
                         MLP run on each pixel's 13 band values. No spatial context.
  unet                   U-Net written from scratch with the Lecture 6 CNN blocks
                         (3x3 conv, ReLU, max-pool) plus up-sampling and skip connections.
  unet_resnet34          U-Net with an ImageNet-pretrained ResNet34 encoder (main model).
  unet_resnet34_scratch  Same architecture, random init: isolates the effect of pretraining.
  deeplabv3plus          Optional comparison.
"""
from __future__ import annotations

import torch
from torch import nn


class PixelMLP(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, hidden=(128, 64), dropout: float = 0.1):
        super().__init__()
        layers, prev = [], in_channels
        for h in hidden:
            layers += [nn.Conv2d(prev, h, kernel_size=1), nn.ReLU(inplace=True), nn.Dropout2d(dropout)]
            prev = h
        layers.append(nn.Conv2d(prev, n_classes, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Classic U-Net (Ronneberger et al., 2015). Input H, W must be divisible by 2**depth."""

    def __init__(self, in_channels: int, n_classes: int, base: int = 32, depth: int = 4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([conv_block(in_channels, chs[0])] +
                                  [conv_block(chs[i], chs[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([conv_block(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


MODEL_NAMES = ["mlp", "unet", "unet_resnet34", "unet_resnet34_scratch", "deeplabv3plus"]


def build_model(name: str, in_channels: int, n_classes: int, pretrained: bool = True) -> nn.Module:
    """pretrained=False skips downloading ImageNet weights (used when loading a checkpoint)."""
    if name == "mlp":
        return PixelMLP(in_channels, n_classes)
    if name == "unet":
        return UNet(in_channels, n_classes)

    import segmentation_models_pytorch as smp  # only needed for the pretrained models

    # With in_channels != 3, smp adapts the first ImageNet conv layer to the extra bands.
    weights = "imagenet" if pretrained else None
    if name == "unet_resnet34":
        return smp.Unet("resnet34", encoder_weights=weights, in_channels=in_channels, classes=n_classes)
    if name == "unet_resnet34_scratch":
        return smp.Unet("resnet34", encoder_weights=None, in_channels=in_channels, classes=n_classes)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus("resnet34", encoder_weights=weights, in_channels=in_channels, classes=n_classes)
    raise ValueError(f"unknown model '{name}', choose from {MODEL_NAMES}")
