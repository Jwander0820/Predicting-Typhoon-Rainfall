#-------------------------------------------------------------#
#   ResNet50的網路部分（PyTorch，對應原Keras數值行為）
#-------------------------------------------------------------#
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame, init_conv, keras_batch_norm


def _conv_valid(in_channels, out_channels, kernel_size, stride=1):
    return init_conv(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, bias=False))


class IdentityBlock(nn.Module):
    def __init__(self, in_channels, kernel_size, filters, dilation_rate=1):
        super().__init__()
        filters1, filters2, filters3 = filters
        self.conv2a = _conv_valid(in_channels, filters1, 1)
        self.bn2a = keras_batch_norm(filters1)
        self.conv2b = Conv2dSame(filters1, filters2, kernel_size, dilation=dilation_rate, bias=False)
        self.bn2b = keras_batch_norm(filters2)
        self.conv2c = _conv_valid(filters2, filters3, 1)
        self.bn2c = keras_batch_norm(filters3)

    def forward(self, x):
        y = F.relu(self.bn2a(self.conv2a(x)))
        y = F.relu(self.bn2b(self.conv2b(y)))
        y = self.bn2c(self.conv2c(y))
        return F.relu(y + x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, kernel_size, filters, strides=2, dilation_rate=1):
        super().__init__()
        filters1, filters2, filters3 = filters
        self.conv2a = _conv_valid(in_channels, filters1, 1, stride=strides)
        self.bn2a = keras_batch_norm(filters1)
        self.conv2b = Conv2dSame(filters1, filters2, kernel_size, dilation=dilation_rate, bias=False)
        self.bn2b = keras_batch_norm(filters2)
        self.conv2c = _conv_valid(filters2, filters3, 1)
        self.bn2c = keras_batch_norm(filters3)
        self.conv1 = _conv_valid(in_channels, filters3, 1, stride=strides)
        self.bn1 = keras_batch_norm(filters3)

    def forward(self, x):
        y = F.relu(self.bn2a(self.conv2a(x)))
        y = F.relu(self.bn2b(self.conv2b(y)))
        y = self.bn2c(self.conv2c(y))
        shortcut = self.bn1(self.conv1(x))
        return F.relu(y + shortcut)


class ResNet50Encoder(nn.Module):
    """Return (f4, f5): stage-4 output (auxiliary branch) and stage-5 output."""

    def __init__(self, in_channels: int, downsample_factor: int = 8) -> None:
        super().__init__()
        if downsample_factor == 16:
            block4_dilation, block5_dilation, block4_stride = 1, 2, 2
        elif downsample_factor == 8:
            block4_dilation, block5_dilation, block4_stride = 2, 4, 1
        else:
            raise ValueError('Unsupported factor - `{}`, Use 8 or 16.'.format(downsample_factor))
        self.conv1 = _conv_valid(in_channels, 64, 3, stride=2)
        self.bn_conv1 = keras_batch_norm(64)
        self.conv2 = _conv_valid(64, 64, 3)
        self.bn_conv2 = keras_batch_norm(64)
        self.conv3 = _conv_valid(64, 128, 3)
        self.bn_conv3 = keras_batch_norm(128)
        self.stage2 = nn.Sequential(
            ConvBlock(128, 3, [64, 64, 256], strides=1),
            IdentityBlock(256, 3, [64, 64, 256]),
            IdentityBlock(256, 3, [64, 64, 256]))
        self.stage3 = nn.Sequential(
            ConvBlock(256, 3, [128, 128, 512]),
            *[IdentityBlock(512, 3, [128, 128, 512]) for _ in range(3)])
        self.stage4 = nn.Sequential(
            ConvBlock(512, 3, [256, 256, 1024], strides=block4_stride),
            *[IdentityBlock(1024, 3, [256, 256, 1024], dilation_rate=block4_dilation) for _ in range(5)])
        self.stage5 = nn.Sequential(
            ConvBlock(1024, 3, [512, 512, 2048], strides=1, dilation_rate=block4_dilation),
            *[IdentityBlock(2048, 3, [512, 512, 2048], dilation_rate=block5_dilation) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn_conv1(self.conv1(F.pad(x, (1, 1, 1, 1)))))
        x = F.relu(self.bn_conv2(self.conv2(F.pad(x, (1, 1, 1, 1)))))
        x = F.relu(self.bn_conv3(self.conv3(F.pad(x, (1, 1, 1, 1)))))
        # Keras pads with zeros before a valid max pool; inputs are >= 0 after ReLU.
        x = F.max_pool2d(F.pad(x, (1, 1, 1, 1)), 3, 2)
        x = self.stage3(self.stage2(x))
        f4 = self.stage4(x)
        f5 = self.stage5(f4)
        return f4, f5


def get_resnet50_encoder(in_channels: int, downsample_factor: int = 8) -> ResNet50Encoder:
    return ResNet50Encoder(in_channels, downsample_factor)
