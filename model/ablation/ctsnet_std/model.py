# -*- coding: utf-8 -*-
"""ctsnet_std —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），只换融合打分方式

标准差打分：w=softmax(std(f_k))，τ=1（离散度型）
投影维 D 固定 1024（与原模型一致），参数差异见 README。
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "std"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION,
                         target_params=None)
