# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_znl —— 定版宽度的「主分支 Z 归一化」消融（纪要新增 ①）

与 ctsnet_vit128_w2048（plain ACA）只差一处：
    f_L ← (f_L − mean_d f_L) / (std_d f_L + ε)      # 逐样本、跨 2048 维
之后照常 s_k = mean_d(f_k)、w = softmax(s)。

用法：model = build(num_classes=600)
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

from base import build_matched   # noqa: E402


ORDERS = {"L": 1, "M": 2, "S": 2}
USE_VIT = True
FUSION = "znorml"
VIT_DIM = 128
OUT_DIM = 2048


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT, fusion=FUSION,
                         target_params=None, vit_dim=VIT_DIM, dim=OUT_DIM)