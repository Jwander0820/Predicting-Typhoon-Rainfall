"""MobileNetV2 encoder for PSPNet (PyTorch, Keras-compatible numerics)."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame, keras_batch_norm


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _bn(channels: int) -> nn.BatchNorm2d:
    return keras_batch_norm(channels, epsilon=1e-3, momentum=0.999)


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, expansion, stride, alpha, filters, block_id, skip_connection, rate=1):
        super().__init__()
        pointwise_filters = _make_divisible(int(filters * alpha), 8)
        self.has_expand = bool(block_id)
        hidden = expansion * in_channels if self.has_expand else in_channels
        if self.has_expand:
            self.expand = Conv2dSame(in_channels, hidden, 1, bias=False)
            self.expand_BN = _bn(hidden)
        self.depthwise = Conv2dSame(hidden, hidden, 3, stride=stride, dilation=rate, groups=hidden, bias=False)
        self.depthwise_BN = _bn(hidden)
        self.project = Conv2dSame(hidden, pointwise_filters, 1, bias=False)
        self.project_BN = _bn(pointwise_filters)
        self.skip_connection = skip_connection
        self.out_channels = pointwise_filters

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs
        if self.has_expand:
            x = F.relu6(self.expand_BN(self.expand(x)))
        x = F.relu6(self.depthwise_BN(self.depthwise(x)))
        x = self.project_BN(self.project(x))
        return inputs + x if self.skip_connection else x


class MobileNetV2Encoder(nn.Module):
    """Return (f4, f5): auxiliary-branch feature and main feature."""

    def __init__(self, in_channels: int, downsample_factor: int = 8) -> None:
        super().__init__()
        if downsample_factor == 16:
            block4_dilation, block5_dilation, block4_stride = 1, 2, 2
        elif downsample_factor == 8:
            block4_dilation, block5_dilation, block4_stride = 2, 4, 1
        else:
            raise ValueError('Unsupported factor - `{}`, Use 8 or 16.'.format(downsample_factor))
        alpha = 1.0
        first_block_filters = _make_divisible(32 * alpha, 8)
        self.Conv = Conv2dSame(in_channels, first_block_filters, 3, stride=2, bias=False)
        self.Conv_BN = _bn(first_block_filters)
        # (filters, stride, expansion, skip, rate)
        specs = [
            (16, 1, 1, False, 1),
            (24, 2, 6, False, 1), (24, 1, 6, True, 1),
            (32, 2, 6, False, 1), (32, 1, 6, True, 1), (32, 1, 6, True, 1),
            (64, block4_stride, 6, False, 1), (64, 1, 6, True, block4_dilation),
            (64, 1, 6, True, block4_dilation), (64, 1, 6, True, block4_dilation),
            (96, 1, 6, False, block4_dilation), (96, 1, 6, True, block4_dilation),
            (96, 1, 6, True, block4_dilation),
            (160, 1, 6, False, block4_dilation), (160, 1, 6, True, block5_dilation),
            (160, 1, 6, True, block5_dilation),
            (320, 1, 6, False, block5_dilation),
        ]
        blocks = []
        channels = first_block_filters
        for block_id, (filters, stride, expansion, skip, rate) in enumerate(specs):
            block = InvertedResidual(channels, expansion, stride, alpha, filters, block_id, skip, rate)
            blocks.append(block)
            channels = block.out_channels
        self.blocks = nn.ModuleList(blocks)
        self.aux_index = 12  # 輔助分支訓練：第12個block之後

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu6(self.Conv_BN(self.Conv(x)))
        f4 = None
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == self.aux_index:
                f4 = x
        return f4, x


def get_mobilenet_encoder(in_channels: int, downsample_factor: int = 8) -> MobileNetV2Encoder:
    return MobileNetV2Encoder(in_channels, downsample_factor)
