# -*- coding: utf-8 -*-
"""fusion_znorml —— 主分支 Z 归一化后再打分融合（纪要新增消融 ①）

分支配置：[("L", 1), ("M", 2), ("S", 2)]，参数量对齐 46.50M。
唯一改动：主分支（ViT 支）特征先逐样本跨维 Z 归一化
    f_L ← (f_L − mean_d f_L) / (std_d f_L + ε)
再照常 s_k = mean_d(f_k)、w = softmax(s)。

用法：model = build(num_classes=600)
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_variant   # noqa: E402


BRANCHES = [("L", 1), ("M", 2), ("S", 2)]


def build(num_classes):
    return build_variant(num_classes, BRANCHES, fusion="znorml")