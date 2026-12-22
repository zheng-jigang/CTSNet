# -*- coding: utf-8 -*-
"""ctsnet_scoz —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），只换融合为 scoz

只对三支打分做样本内 z-score（特征不动，τ=1）
参数量按 46.50M 自动对齐。
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "scoz"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)
