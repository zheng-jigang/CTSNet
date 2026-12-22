# -*- coding: utf-8 -*-
"""ctsnet_dmfo —— 深度匹配的一阶对照（depth-matched first-order control）

目的（对应审稿意见 R2.2）
------------------------
原消融里「一阶 vs 二阶」是拿 L1M1S1（一条支路只有一级卷积）去比 L1M2S2
（同一支路里级联两级 Gabor），两者层数不同，审稿人完全可以说
「二阶赢是因为多了一层卷积、多了非线性，而不是因为阶数」。

本变体把两条混淆因素拆开：
  · 深度（层数）保持不变：每个二阶支仍然是「两级卷积 + 竞争归一 + SE + PPU」；
  · 宽度/感受野/下游头保持不变：n_competitor、kernel size、stride、padding、o1/o2 全同；
  · 唯一改动：第二级的 Gabor 带通（零均值振荡核，级联后形成二阶响应）
    替换为同尺寸的普通 nn.Conv2d（单级线性滤波 = 一阶）。
于是 L1M2S2 / 本变体 / L1M1S1 三点构成：
    二阶（级联带通） <-> 二阶架构 + 一阶算子 <-> 一阶（无第二级）
参数量仍由 base.PARAM_TARGET（46.50M）反推投影宽度对齐。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

try:                                        # 作为 model.ablation.<方案> 导入
    from ...base import build_matched
except ImportError:                         # 作为顶层包导入
    from base import build_matched


ORDERS = {"L": 1, "M": 2, "S": 2}   # 与 ctsnet_orig 完全相同的尺度-阶次配置
SECOND = "plain"                    # 但第二级用一阶算子
USE_VIT = True


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT, second=SECOND)