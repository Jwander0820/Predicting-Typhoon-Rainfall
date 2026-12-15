"""PyTorch building blocks that reproduce the original Keras layer behaviour.

The thesis models were written with ``tf.keras``. These helpers keep the
same numerical conventions so converted weights give the same predictions:

- ``padding="same"`` in TensorFlow pads asymmetrically (extra row/column at
  the bottom/right) when the total padding is odd, e.g. stride 2 on an even
  input. :func:`same_padding` reproduces that rule.
- ``AveragePooling2D(padding="same")`` excludes padded cells from the mean.
- Keras ``he_normal`` uses a truncated normal; ``glorot_uniform`` is Keras'
  default kernel initializer. Matching them keeps retraining behaviour close.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

IntPair = Union[int, Tuple[int, int]]


def _pair(value: IntPair) -> Tuple[int, int]:
    return (value, value) if isinstance(value, int) else (int(value[0]), int(value[1]))


def same_padding(size: Sequence[int], kernel: IntPair, stride: IntPair = 1,
                 dilation: IntPair = 1) -> Tuple[int, int, int, int]:
    """Return ``F.pad`` amounts (left, right, top, bottom) for TF ``same`` padding."""
    kernel, stride, dilation = _pair(kernel), _pair(stride), _pair(dilation)
    pads = []
    for length, k, s, d in zip(size, kernel, stride, dilation):
        effective = (k - 1) * d + 1
        output = math.ceil(length / s)
        total = max((output - 1) * s + effective - length, 0)
        pads.append((total // 2, total - total // 2))
    (top, bottom), (left, right) = pads
    return left, right, top, bottom


def he_normal_(tensor: torch.Tensor) -> torch.Tensor:
    """Keras ``he_normal``: truncated normal, std = sqrt(2 / fan_in) / 0.8796."""
    fan_in = tensor.shape[1] * tensor[0][0].numel()
    std = math.sqrt(2.0 / fan_in) / 0.87962566103423978
    return nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2 * std, b=2 * std)


def init_conv(conv: nn.Module, initializer: str = "glorot_uniform") -> nn.Module:
    """Apply a Keras-style initializer to a convolution and zero its bias."""
    if initializer == "he_normal":
        he_normal_(conv.weight)
    elif initializer == "glorot_uniform":
        nn.init.xavier_uniform_(conv.weight)
    else:
        raise ValueError(f"Unsupported initializer: {initializer}")
    if getattr(conv, "bias", None) is not None:
        nn.init.zeros_(conv.bias)
    return conv


class Conv2dSame(nn.Conv2d):
    """``nn.Conv2d`` with TensorFlow ``padding="same"`` semantics."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: IntPair,
                 stride: IntPair = 1, dilation: IntPair = 1, groups: int = 1,
                 bias: bool = True, initializer: str = "glorot_uniform") -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride,
                         padding=0, dilation=dilation, groups=groups, bias=bias)
        init_conv(self, initializer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = same_padding(x.shape[-2:], self.kernel_size, self.stride, self.dilation)
        if any(pad):
            x = F.pad(x, pad)
        return super().forward(x)


def avg_pool_same(x: torch.Tensor, kernel: IntPair, stride: IntPair) -> torch.Tensor:
    """TensorFlow ``AveragePooling2D(padding="same")``; padding is not counted."""
    kernel, stride = _pair(kernel), _pair(stride)
    pad = same_padding(x.shape[-2:], kernel, stride)
    if not any(pad):
        return F.avg_pool2d(x, kernel, stride)
    ones = torch.ones((1, 1) + tuple(x.shape[-2:]), dtype=x.dtype, device=x.device)
    summed = F.avg_pool2d(F.pad(x, pad), kernel, stride, divisor_override=1)
    counts = F.avg_pool2d(F.pad(ones, pad), kernel, stride, divisor_override=1)
    return summed / counts


def keras_batch_norm(channels: int, epsilon: float = 1e-3, momentum: float = 0.99) -> nn.BatchNorm2d:
    """BatchNorm with Keras defaults (Keras momentum m equals PyTorch 1 - m)."""
    return nn.BatchNorm2d(channels, eps=epsilon, momentum=1.0 - momentum)
