"""FCN-8s with a VGG16 encoder (PyTorch).

輸入長寬必須能被32整除，因為做了五次2x2 max pooling。
輸出為各類別 logits（NCHW），未經 softmax。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame, init_conv


def _transpose(in_channels: int, out_channels: int, factor: int) -> nn.ConvTranspose2d:
    layer = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=factor, stride=factor, bias=False)
    return init_conv(layer)


class FCN8Net(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        widths = ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3))
        channels = in_channels
        for block_index, (filters, count) in enumerate(widths, start=1):
            for conv_index in range(1, count + 1):
                self.add_module(f"block{block_index}_conv{conv_index}", Conv2dSame(channels, filters, 3))
                channels = filters
        n = 4096
        self.conv6 = Conv2dSame(512, n, 7)
        self.conv7 = Conv2dSame(n, n, 1)
        self.conv7_up4 = _transpose(n, num_classes, 4)
        self.pool4_11 = Conv2dSame(512, num_classes, 1)
        self.pool4_up2 = _transpose(num_classes, num_classes, 2)
        self.pool3_11 = Conv2dSame(256, num_classes, 1)
        self.output_up8 = _transpose(num_classes, num_classes, 8)
        self.widths = widths

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pools = []
        for block_index, (_, count) in enumerate(self.widths, start=1):
            for conv_index in range(1, count + 1):
                x = F.relu(getattr(self, f"block{block_index}_conv{conv_index}")(x))
            x = F.max_pool2d(x, 2, 2)
            pools.append(x)
        pool3, pool4, pool5 = pools[2], pools[3], pools[4]
        o = F.relu(self.conv6(pool5))
        conv7 = F.relu(self.conv7(o))
        conv7_4 = self.conv7_up4(conv7)
        pool411_2 = self.pool4_up2(F.relu(self.pool4_11(pool4)))
        pool311 = F.relu(self.pool3_11(pool3))
        return self.output_up8(pool411_2 + pool311 + conv7_4)


def FCN8(input_shape=(256, 256, 3), num_classes=2):
    return FCN8Net(int(input_shape[-1]), num_classes)
