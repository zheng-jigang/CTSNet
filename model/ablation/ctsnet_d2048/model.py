# -*- coding: utf-8 -*-
"""ctsnet_d2048 —— ctsnet_orig 的三支投影头部由 1024 加宽到 2048

除投影宽度（fc1/fc2/fc3 与 ArcFace 的 in_features）外，分支核尺寸、
Gabor 阶数、ViT 位置、ACA 融合逻辑与 D:\\PythonProject3\\ctsnet.py 的原生
CTSNet 完全一致，用于检验「输出特征维度 1024 → 2048」的跨库收益。

用法：model = build(num_classes=460)
"""

import sys
from pathlib import Path

import torch.nn as nn

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import cts, make_arcface   # noqa: E402


DIM = 2048


def build(num_classes):
    net = cts.CTSNet(num_classes)
    net.fc1 = nn.Linear(net.fc1.in_features, DIM)
    net.fc2 = nn.Linear(net.fc2.in_features, DIM)
    net.fc3 = nn.Linear(net.fc3.in_features, DIM)
    net.arclayer = make_arcface(DIM, num_classes)
    return net
