"""Unet family used in the thesis (PyTorch).

模型輸入為 NCHW 張量，輸出為每個像素各類別的 logits（未經 softmax）。
需要機率時請自行 ``torch.softmax(output, dim=1)``；推論只取 argmax，
與 Keras 版本 softmax 後 argmax 的結果相同。

解碼器卷積的建立順序與 Keras 版本一致（conv2d、conv2d_1、...），
權重轉換工具依此順序對應。
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame
from nets.vgg16 import FEATURE_CHANNELS, VGG16Encoder


class UNet(nn.Module):
    """VGG16 encoder + Unet decoder.

    ``decoder_channels`` lists the decoder stage widths from deepest to
    shallowest. Each stage upsamples (nearest, x2), concatenates the skip
    feature first and the upsampled tensor second (same as Keras
    ``Concatenate(axis=3)([feat, up])``), then applies two 3x3 ReLU convs.
    Dropout(0.5) follows the first (deepest) stage, as in the original code.
    """

    def __init__(self, in_channels: int, num_classes: int, decoder_channels: Sequence[int]) -> None:
        super().__init__()
        depth = len(decoder_channels) + 1
        self.encoder = VGG16Encoder(in_channels, depth)
        self.decoder = nn.ModuleList()
        below = FEATURE_CHANNELS[depth - 1]
        for stage, out_channels in enumerate(decoder_channels):
            skip = FEATURE_CHANNELS[depth - 2 - stage]
            self.decoder.append(nn.ModuleList([
                Conv2dSame(skip + below, out_channels, 3, initializer="he_normal"),
                Conv2dSame(out_channels, out_channels, 3, initializer="he_normal"),
            ]))
            below = out_channels
        self.dropout = nn.Dropout(0.5)
        self.classifier = Conv2dSame(below, num_classes, 1)
        self.in_channels = in_channels
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        x = features[-1]
        for stage, (first, second) in enumerate(self.decoder):
            skip = features[-2 - stage]
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = torch.cat([skip, x], dim=1)
            x = F.relu(first(x))
            x = F.relu(second(x))
            if stage == 0:
                x = self.dropout(x)
        return self.classifier(x)


def _channels(input_shape: Sequence[int]) -> int:
    """Input shapes stay in the historical (height, width, channels) order."""
    return int(input_shape[-1])


def Unet5(input_shape=(256, 256, 3), num_classes=21):   # 原始論文版本
    return UNet(_channels(input_shape), num_classes, (512, 256, 128, 64))


def Unet3(input_shape=(256, 256, 3), num_classes=21):
    return UNet(_channels(input_shape), num_classes, (128, 64))


def Unet4(input_shape=(256, 256, 3), num_classes=21):
    return UNet(_channels(input_shape), num_classes, (256, 128, 64))


def Unet6(input_shape=(256, 256, 3), num_classes=21):   # 完整版約254MB
    return UNet(_channels(input_shape), num_classes, (1024, 512, 256, 128, 64))
