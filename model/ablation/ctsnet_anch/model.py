# -*- coding: utf-8 -*-
"""ctsnet_anch —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），融合换成锚一致性 ACA

AnchConsFusion = 锚一致性 ACA：
    分支特征先 L2 归一化（把幅值/直流电平彻底除掉），
    以稳健的大尺度支 L 为锚，M/S 的打分 = beta·cos(f_k, f_L) + b_k，
    L 自身只保留一个自由偏置 b_L；softmax 后加权混合原始特征。

参数：只多 4 个（bias 3 + log_beta 1）。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "anch"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)