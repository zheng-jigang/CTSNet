# -*- coding: utf-8 -*-
"""ctsnet_so_novit -- the proposed assignment without the Transformer

Built on model/base.build_matched at the shipped width: ViT dim 128, projection D = 2048.
That is the same capacity as the model reported in the paper (45.57M at 600 classes),
so the only thing this variant changes is the presence of the Transformer.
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
FUSION = "aca"
VIT_DIM = 128
OUT_DIM = 2048


def build(num_classes, **_):
    return build_matched(num_classes, ORDERS, use_vit=USE_VIT, fusion=FUSION,
                         target_params=None, vit_dim=VIT_DIM, dim=OUT_DIM)
