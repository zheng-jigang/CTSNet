# -*- coding: utf-8 -*-
"""fusion_normmag —— 按特征 L2 幅值归一化加权

分支配置：[("L", 1), ("M", 2), ("S", 2)]
用法：model = build(num_classes=600)
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_variant, cts   # noqa: E402


BRANCHES = [("L", 1), ("M", 2), ("S", 2)]


def build(num_classes):
    return build_variant(num_classes, BRANCHES, fusion="normmag")
