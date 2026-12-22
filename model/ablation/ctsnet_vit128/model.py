# -*- coding: utf-8 -*-
"""ctsnet_vit128 —— ViT embedding width 512 -> 128, everything else identical to the L1-M2-S2 backbone

改动只有两处：
    ViT(..., dim=128, ...)                     # 原 512
    fc1 = Linear(7*7*128, 1024)  = Linear(6272, 1024)   # 原 Linear(25088, 1024)

ViT 输出是 49 个 patch token（7×7，不做 cls 池化），所以输出宽度
49×dim 从 25088 降到 6272，fc1 的参数量随之从 25.7M 降到 6.4M。
fc2 / fc3 / 三支卷积 / ACA / ArcFace 均不变。总参数 46.50M → 23.32M。

用法：model = build(num_classes=460)
"""
import os
import sys
from pathlib import Path

import torch.nn as nn

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import cts, make_arcface   # noqa: E402


VIT_DIM = 128
GRID = 7                     # ViT 输入特征图 7×7
OUT_DIM = int(os.environ.get("CTS_DIM", "1024"))   # branch projection width; default matches the L1-M2-S2 backbone


def build(num_classes):
    net = cts.CTSNet(num_classes)
    net.vit1 = cts.ViT(
        image_size=GRID, patch_size=1, channels=24, num_classes=num_classes,
        depth=2, heads=16, dim=VIT_DIM, dim_for_head=64, dim_for_mlp=384,
        dropout=0.1, emb_dropout=0.1,
    )
    net.fc1 = nn.Linear(GRID * GRID * VIT_DIM, OUT_DIM)
    net.fc2 = nn.Linear(net.fc2.in_features, OUT_DIM)
    net.fc3 = nn.Linear(net.fc3.in_features, OUT_DIM)
    net.arclayer = make_arcface(OUT_DIM, num_classes)
    return net
