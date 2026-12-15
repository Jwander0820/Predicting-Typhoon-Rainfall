"""PSPNet with MobileNetV2 or ResNet50 backbone (PyTorch).

輸出為各類別 logits（NCHW），未經 softmax；``aux_branch=True`` 時回傳
``(aux, main)``，順序與原 Keras 模型的兩個輸出相同。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from nets.layers import Conv2dSame, avg_pool_same, keras_batch_norm
from nets.mobilenetv2 import get_mobilenet_encoder
from nets.resnet50 import get_resnet50_encoder


def resize_images(x, size):
    """``tf.image.resize(method="bilinear")`` equivalent (half-pixel centers)."""
    return F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)


class PoolBlock(nn.Module):
    """分區域進行平均池化，1x1卷積調整通道數，再resize回特徵層大小。"""

    def __init__(self, pool_factor: int, out_channel: int) -> None:
        super().__init__()
        self.pool_factor = pool_factor
        self.conv = Conv2dSame(out_channel, out_channel // 4, 1, bias=False)
        self.bn = keras_batch_norm(out_channel // 4)

    def forward(self, feats):
        h, w = feats.shape[-2:]
        size = (int(round(float(h) / self.pool_factor)), int(round(float(w) / self.pool_factor)))
        x = avg_pool_same(feats, size, size)
        x = F.relu(self.bn(self.conv(x)))
        return resize_images(x, (h, w))


class PSPNet(nn.Module):
    def __init__(self, in_channels, n_classes, downsample_factor=8, backbone="resnet50", aux_branch=False):
        super().__init__()
        if backbone == "mobilenet":
            self.backbone = get_mobilenet_encoder(in_channels, downsample_factor=downsample_factor)
            out_channel, aux_channel = 320, 96
        elif backbone == "resnet50":
            self.backbone = get_resnet50_encoder(in_channels, downsample_factor=downsample_factor)
            out_channel, aux_channel = 2048, 1024
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, resnet50.'.format(backbone))
        #	PSP模塊，分別分割成1x1、2x2、3x3、6x6的區域
        self.pool_blocks = nn.ModuleList(PoolBlock(p, out_channel) for p in (1, 2, 3, 6))
        self.conv = Conv2dSame(out_channel * 2, out_channel // 4, 3, bias=False)
        self.bn = keras_batch_norm(out_channel // 4)
        self.dropout = nn.Dropout(0.1)
        self.classifier = Conv2dSame(out_channel // 4, n_classes, 1)
        self.aux_branch = aux_branch
        if aux_branch:
            self.branch_conv1 = Conv2dSame(aux_channel, out_channel // 8, 3, bias=False)
            self.branch_batchnor1 = keras_batch_norm(out_channel // 8)
            self.branch_dropout = nn.Dropout(0.1)
            self.branch_conv2 = Conv2dSame(out_channel // 8, n_classes, 1)

    def forward(self, x):
        size = x.shape[-2:]
        f4, o = self.backbone(x)
        o = F.relu(self.bn(self.conv(
            torch.cat([o] + [block(o) for block in self.pool_blocks], dim=1))))
        o = resize_images(self.classifier(self.dropout(o)), size)
        if not self.aux_branch:
            return o
        f4 = F.relu(self.branch_batchnor1(self.branch_conv1(f4)))
        f4 = resize_images(self.branch_conv2(self.branch_dropout(f4)), size)
        return f4, o


def pspnet(inputs_size, n_classes, downsample_factor=8, backbone="resnet50", aux_branch=False):
    """``inputs_size`` keeps the historical (height, width, channels) order."""
    return PSPNet(int(inputs_size[-1]), n_classes, downsample_factor, backbone, aux_branch)
