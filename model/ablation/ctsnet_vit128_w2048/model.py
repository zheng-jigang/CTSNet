# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048 —— ViT dim 128 + 三支投影宽度 2048

与 ctsnet_vit128 的差别只有投影宽度：fc1/fc2/fc3 输出 1024→2048，
ArcFace 同步加宽；ViT 仍是 dim=128（fc1 输入 6272）。
参数量 45.57M（600 类），与原版 46.50M 基本持平，特征维度翻倍。
"""
import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def build(num_classes):
    _base.OUT_DIM = OUT_DIM     # 覆盖兄弟模块的投影宽度
    return _base.build(num_classes)
