# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_catlin —— 定版宽度的「三支拼接 + 单层线性」消融（纪要新增 ②）

三个分支各 2048 维，拼接成 6144 维后用一层线性映射回 2048 维：
    z = Linear(6144 → 2048)([f_L ; f_M ; f_S])
softmax 竞争被去掉，新增参数 6144×2048 + 2048 ≈ 12.60M。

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
FUSION = "catlin"
VIT_DIM = 128
OUT_DIM = 2048


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT, fusion=FUSION,
                         target_params=None, vit_dim=VIT_DIM, dim=OUT_DIM)