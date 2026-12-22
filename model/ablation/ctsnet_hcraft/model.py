# -*- coding: utf-8 -*-
"""ctsnet_hcraft —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），融合换成纯手工规则

HandCraftDegFusion：零参数，全部常数手工标定。
    q    = log10 Var(∇²x)          逐样本清晰度（免标签）
    w_L' = σ(1.5(q + 2.60))        清晰 → 抬大尺度（ViT 全局）
    w_S' = σ(1.5(q + 2.35))        很清晰才抬小尺度（细脊线）
    w_M' = σ(−1.5(q + 2.60)) + 0.15   变糊 → 中尺度兜底
    w    = w' / Σw'

权重是输入图像质量的确定函数，不含任何 nn.Parameter，
因此优化器无法通过记忆训练集配比来"作弊"；主干只能去适配这条固定规则。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "hcraft"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)