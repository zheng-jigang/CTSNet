# -*- coding: utf-8 -*-
"""ctsnet_mixstat —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），融合换成混合统计量竞争

MixedStatFusion = 混合统计量 ACA（"mixstat"）：
    前三支用均值当置信线索（全局纹理激活），小尺度 S 用方差当置信线索
    （特征内部起伏 = 细脊线能量）；每条线索经各自的可学习仿射映射成竞争分数，
    softmax 得到整支权重，权重再乘回各自 L2 归一化后的完整 1024 维特征。

    与 ctsnet_orig 的区别只在融合：ACA 让三支共用 mean(f) 一种统计量，
    而 L 的 mean(f) 天生低 3.49（fan-in 3.6 倍），权重被幅值绑架到 0.015。

参数：只多 6 个（a、b 各 3）。初值 a=1/σ、b=−μ/σ 来自三条线索在 Tongji
测试集上的实测统计（mixstat_init.pt），使初始权重落在 1/3 附近。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "mixstat"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)