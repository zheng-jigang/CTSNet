# -*- coding: utf-8 -*-
"""ctsnet_vatt —— L1M2S2 + ViT，融合换成"向量内部注意力 + 幅值对齐"的竞争融合

AlignVecAttFusion（"vatt"）：
    cb2 / cb3 先沿 1024 维做 softmax 内部注意力并调制自身特征；
    ViT 支按 cb2/cb3 调制后的平均幅值做对齐；
    三支各出一个置信标量（L/M 用归一化均值，S 用内部注意力汇聚），
    跨分支 softmax 得到权重，权重乘回对齐后的原始特征。

与 ctsnet_orig 的区别只在融合：原 ACA 用未归一化的 mean(f) 直接竞争，
L 支因 fan-in 大、均值低 3.49 被压到 w≈0.015；本方案把"打分"和"混合"
分开 —— 打分看归一化后的方向（消掉幅值偏置），混合看幅值（保住判别信息）。

参数：只多 3 个（g_L/g_M/g_S，无偏置）。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "vatt"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)