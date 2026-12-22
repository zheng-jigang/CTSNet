# -*- coding: utf-8 -*-
"""ctsnet_padg2 —— PA-Deg v2（gamma = [+0.8, 0, −0.8]）

与 ctsnet_padg 唯一差别：负 gn（模糊/低清）时只压 S、不抬 M，
因为频带实测里 M 在 clean 和 blur/down 下都是最好的锚。
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from base import build_matched   # noqa: E402

ORDERS = {"L": 1, "M": 2, "S": 2}
FUSION = "padg2"


def build(num_classes):
    return build_matched(num_classes, ORDERS, use_vit=True, fusion=FUSION)