"""VGG16-style encoder shared by the Unet family (PyTorch).

原始Unet論文版本為五層，此處加到六層。``depth`` 只建立實際會用到的
區塊：例如 Unet3 只連到第三層特徵，Keras 版本未連到輸出的層也不會
存進權重檔，所以這裡同樣不建立，參數量與原模型一致。
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame

# (filters, number of 3x3 convolutions) for block1..block6
VGG_BLOCKS: Tuple[Tuple[int, int], ...] = ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3), (1024, 3))
FEATURE_CHANNELS: Tuple[int, ...] = tuple(filters for filters, _ in VGG_BLOCKS)


class VGG16Encoder(nn.Module):
    """Return feat1..feat{depth}; layer names match Keras ``blockN_convM``."""

    def __init__(self, in_channels: int, depth: int = 6) -> None:
        super().__init__()
        if not 1 <= depth <= len(VGG_BLOCKS):
            raise ValueError(f"VGG16 encoder depth must be 1..{len(VGG_BLOCKS)}")
        self.depth = depth
        channels = in_channels
        for block_index, (filters, count) in enumerate(VGG_BLOCKS[:depth], start=1):
            for conv_index in range(1, count + 1):
                self.add_module(f"block{block_index}_conv{conv_index}",
                                Conv2dSame(channels, filters, 3))
                channels = filters

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []
        for block_index, (_, count) in enumerate(VGG_BLOCKS[:self.depth], start=1):
            if block_index > 1:
                x = F.max_pool2d(x, 2, 2)
            for conv_index in range(1, count + 1):
                x = F.relu(getattr(self, f"block{block_index}_conv{conv_index}")(x))
            features.append(x)
        return features


def VGG16(in_channels: int, depth: int = 6) -> VGG16Encoder:
    """Backward-compatible factory name."""
    return VGG16Encoder(in_channels, depth)
