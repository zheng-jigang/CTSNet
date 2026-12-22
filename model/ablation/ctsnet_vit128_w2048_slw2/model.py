# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_slw2 —— 局部共享权重的两组权重融合（等幅版本）

同 ctsnet_vit128_w2048_slw，唯一差别是局部组先取平均再乘共享权重：

    feat = w_global * x1 + w_local * (x2 + x3) / 2

这样局部组与全局支的总幅值同量级（二者权重之和为 1，与三支独立权重时的
和式同尺度），用于区分“共享权重本身有用”与“局部组被放大 2 倍”这两个因素。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _slw2_forward_shared(self, x):
    x1 = self.cb1(x)
    x2 = self.cb2(x)
    x3 = self.cb3(x)

    x2 = x2.view(x2.shape[0], -1)
    x3 = x3.view(x3.shape[0], -1)

    x1 = self.vit1(x1)
    x1 = x1.view(x1.shape[0], -1)

    x1 = self.fc1(x1)
    x2 = self.fc2(x2)
    x3 = self.fc3(x3)

    stacked_pair = torch.stack([x2, x3], dim=1)          # [B,2,D]
    score_local = stacked_pair.mean(dim=(-1, -2))        # [B]
    score_global = x1.mean(dim=-1)                       # [B]

    score = torch.stack([score_local, score_global], dim=-1)   # [B,2]
    attn = F.softmax(score, dim=-1)                            # [B,2]
    w_local = attn[:, 0:1, None]                               # [B,1,1]
    w_global = attn[:, 1:2, None]                              # [B,1,1]

    feat_local = (stacked_pair * w_local).sum(dim=1) / 2.0     # w_local*(x2+x3)/2
    return w_global.squeeze(1) * x1 + feat_local               # [B,D]


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net._forward_shared = _slw2_forward_shared.__get__(net, type(net))
    return net