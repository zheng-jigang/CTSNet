# -*- coding: utf-8 -*-
"""ctsnet_so_novit_tb -- the proposed assignment without the Transformer, final aggregation

Order grid under the final aggregation rule: aca_tb (ACA + learned temperature + learned
offsets). Width is the shipped one (ViT dim 128, projection D = 2048), so the only thing
this variant changes relative to the proposed model is the presence of the Transformer.
"""
import sys
from pathlib import Path

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

try:
    from ...base import build_matched
except ImportError:
    from base import build_matched


ORDERS = {'L': 1, 'M': 2, 'S': 2}
USE_VIT = False
FUSION = "aca_tb"
VIT_DIM = 128
OUT_DIM = 2048


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT, fusion=FUSION,
                         target_params=None, vit_dim=VIT_DIM, dim=OUT_DIM)
