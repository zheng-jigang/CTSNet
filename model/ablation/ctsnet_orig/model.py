# -*- coding: utf-8 -*-
"""ctsnet —— 论文原始配置：大核一阶 + 中核二阶 + 小核二阶，ACA 融合

分支配置：[("L", 1), ("M", 2), ("S", 2)]
用法：model = build(num_classes=600)
"""

import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_variant, cts, make_arcface   # noqa: E402


BRANCHES = [("L", 1), ("M", 2), ("S", 2)]


def build(num_classes):
    # 原始配置直接实例化论文里的原生 CTSNet（逐层一致，作为其它变体的对照锚点）
    net = cts.CTSNet(num_classes)
    # 只把分类头换成全局统一实现：原生 ctsnet.py 里那份 ArcMarginProduct 与
    # heads.ArcMarginProduct 数学完全一致（s=30, m=0.5, easy_margin=False），
    # 换过来是为了让所有模型共用同一份头代码，state_dict 的键名与形状都不变。
    old = getattr(net, "arclayer", None)
    if old is not None:
        net.arclayer = make_arcface(old.in_features, num_classes)
    return net
