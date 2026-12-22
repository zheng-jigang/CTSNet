# -*- coding: utf-8 -*-
"""ctsnet_padg —— 与 ctsnet_orig 同结构（L1 M2 S2 + ViT），融合换成 PA-Deg

PA-Deg = 退化感知 + 先验锚定 + 分组竞争：
    1) 逐样本算 gn = clamp(log10 Var(∇²x) − log10(0.0028), −3, 3)，免标签；
    2) 打分仍用「与可学习方向的余弦」，1024 维切 8 组各自竞争后平均；
    3) logits = s/tau + b_k + gamma_k · gn，gamma 符号固定（+0.8/−0.4/−0.4）。

符号来源是频带实测（test/scale_band_probe.py），不是拍的：
    noise40  → L 带(16-32px) 最好 → gn 大 → 抬 L
    bright   → L 带略好          → gn 中 → 小幅抬 L
    clean    → M 带(8-16px) 最好 → gn≈0 → 中性先验 (L.34/M.37/S.29)
    blur/down→ M 带最好          → gn 小 → 抬 M/S

参数量：比 ctsnet_orig 多 1031（u 1024 + log_tau 1 + bias 3 + gamma 3）。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "padg"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)