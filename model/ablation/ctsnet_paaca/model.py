# -*- coding: utf-8 -*-
"""ctsnet_paaca —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），只把融合换成 PA-ACA

PA-ACA = 先验锚定 + 分组竞争：
    打分用「与可学习方向的余弦」（除以 ‖f‖，消掉直流电平），
    1024 维切 8 组各自竞争后平均，整支权重被尺度先验 b 拉住。
    b 初始化为 L=0.55、M=S=0.225 —— 起点就是"大尺度主导"，证据充分时才偏离。

参数量：与 ctsnet_orig 几乎相同（只多 1028 个参数：u 1024 + log_tau 1 + bias 3）。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "paaca"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)