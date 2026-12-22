# -*- coding: utf-8 -*-
"""fusion_catlin —— 三支拼接 + 单层线性映射（纪要新增消融 ②）

分支配置：[("L", 1), ("M", 2), ("S", 2)]。
融合：z = Linear(3D → D)([f_L ; f_M ; f_S])，没有 softmax 竞争。
D = 1024 时新增 3×1024×1024 + 1024 ≈ 3.15M，总参数约 49.65M。

用法：model = build(num_classes=600)
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_variant   # noqa: E402


BRANCHES = [("L", 1), ("M", 2), ("S", 2)]


def build(num_classes):
    return build_variant(num_classes, BRANCHES, fusion="catlin")