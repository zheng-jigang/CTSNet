# -*- coding: utf-8 -*-
"""fusion_taub3 —— 定版规则（ACA + 可学习温度 + 逐支偏置）的 1024 维消融版

分支配置：[("L", 1), ("M", 2), ("S", 2)]，参数量对齐到原生 CTSNet 的 46.50M
（融合表所有行都在这个宽度上训练，因此只差聚合规则）。

融合式：w = softmax((mean_d(f_k) + b_k) / τ)，τ = softplus(log_tau) + 0.05，
b 初值由长度配额给出 (−0.200, +0.115, +0.085)。

用法：model = build(num_classes=600)
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_variant   # noqa: E402


BRANCHES = [("L", 1), ("M", 2), ("S", 2)]


def build(num_classes):
    return build_variant(num_classes, BRANCHES, fusion="aca_tb")