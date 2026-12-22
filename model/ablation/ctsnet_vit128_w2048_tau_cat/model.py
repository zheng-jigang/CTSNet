# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_tau_cat —— 定版 tau + CCNet 式拼接 (cat(x_1, x_2))

相对 ctsnet_vit128_w2048_tau 的唯一结构改动：
    CompetitiveBlock.forward 中 if_second=True 时，
    不再只用二阶竞争图 x_2 → conv1_2，
    而是把一阶竞争图 x_1 与二阶竞争图 x_2 沿通道维拼接后送 conv1_2：

        x = torch.cat((x_1, x_2), dim=1)      # [B, 2*n, H, W]
        x = self.conv1_2(x)                   # Conv2d(2*n, 32, 5, 1, 0)

影响范围：cb2 (n=36) 与 cb3 (n=18) 的 conv1_2 输入通道翻倍（72 / 36），
参数量 +43,200（cb2 +28,800，cb3 +14,400），其余（Gabor 参数、ViT、投影、ArcFace、
tau）与定版完全一致；输出的空间尺寸不变，fc2/fc3 输入维度不变。

cb1 是 if_second=False（一阶支，接 ViT），结构不动。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))
from base import cts          # noqa: E402  (ctsnet.py 真身模块)

import model.ablation.ctsnet_vit128_w2048_tau as _tau   # noqa: E402


class CatCompetitiveBlock(cts.CompetitiveBlock):
    """CCNet 原版式多阶拼接：if_second=True → cat(x_1, x_2) 后进下游卷积头。"""

    def __init__(self, channel_in, n_competitor, ksize, stride, padding,
                 init_ratio=1, o1=32, o2=24, if_second=False):
        super().__init__(channel_in, n_competitor, ksize, stride, padding,
                         init_ratio, o1, o2, if_second)
        if self.if_second:
            # 拼接后通道 2*n_competitor
            self.conv1_2 = nn.Conv2d(2 * n_competitor, o1, 5, 1, 0)

    def forward(self, x):
        x = self.gabor_conv2d_1(x)
        x1_1 = self.argmax(x)
        x1_2 = self.argmax_x(x)
        x1_3 = self.argmax_y(x)
        x_1 = self.weight_chan * x1_1 + self.weight_spa * (x1_2 + x1_3)
        x_1 = self.se1(x_1)
        if self.if_second:
            x = self.gabor_conv2d_2(x)
            x2_1 = self.argmax(x)
            x2_2 = self.argmax_x(x)
            x2_3 = self.argmax_y(x)
            x_2 = self.weight_chan * x2_1 + self.weight_spa * (x2_2 + x2_3)
            x_2 = self.se2(x_2)
            x = torch.cat((x_1, x_2), dim=1)      # ← 唯一改动
            x = self.conv1_2(x)
            x = self.maxpool(x)
            x = self.conv2_2(x)
            return x
        x_1 = self.conv1(x_1)
        x_1 = self.maxpool(x_1)
        return x_1


def build(num_classes):
    net = _tau.build(num_classes)                 # ViT128 + D=2048 + tau 前向
    # 把二阶支 (cb2, cb3) 换成拼接版；超参与定版一致
    net.cb2 = CatCompetitiveBlock(channel_in=1, n_competitor=36, ksize=17, stride=3,
                                  padding=0, init_ratio=0.5, if_second=True)
    net.cb3 = CatCompetitiveBlock(channel_in=1, n_competitor=18, ksize=7, stride=3,
                                  padding=0, init_ratio=0.25, if_second=True)
    return net