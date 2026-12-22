# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_haca —— 分层 ACA 融合（M+S 先融合，再与 L 融合）

与 ctsnet_vit128_w2048 唯一差别是融合顺序：
    原版： stack(L, M, S) -> mean-score -> softmax(3) -> 加权求和
    本版： x23 = ACA(M, S);  feat = ACA(L, x23)
其余结构、宽度（ViT dim 128、三支投影 2048）、ArcFace 完全一致。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _haca_forward_shared(self, x):
    x1_1 = self.cb1(x)
    x2 = self.cb2(x)
    x3 = self.cb3(x)

    x3 = x3.view(x3.shape[0], -1)
    x2 = x2.view(x2.shape[0], -1)

    x1_1 = self.vit1(x1_1)
    x1_1 = x1_1.view(x1_1.shape[0], -1)

    x1 = self.fc1(x1_1)
    x2 = self.fc2(x2)
    x3 = self.fc3(x3)

    def aca(a, b):
        st = torch.stack([a, b], dim=1)          # [B, 2, D]
        w = F.softmax(st.mean(dim=-1), dim=-1)   # [B, 2]
        return (st * w.unsqueeze(-1)).sum(dim=1)

    x23 = aca(x2, x3)
    return aca(x1, x23)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM          # 与 w2048 一致：投影 2048
    net = _base.build(num_classes)
    net._forward_shared = _haca_forward_shared.__get__(net, type(net))
    return net