# -*- coding: utf-8 -*-
"""ctsnet_l2m1s2 —— 尺度-阶次：L二阶 + M一阶 + S二阶

分支配置：[("L", 2), ("M", 1), ("S", 2)]；ViT 接在第一支（大核 L）之后
投影宽度由 base.PARAM_TARGET（46.50M）反推，与 ctsnet_orig 参数量相当。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

try:                                        # 作为 model.ablation.<方案> 导入
    from ...base import build_matched
except ImportError:                         # 作为顶层包导入
    from base import build_matched


ORDERS = {"L": 2, "M": 1, "S": 2}
USE_VIT = True


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT)
