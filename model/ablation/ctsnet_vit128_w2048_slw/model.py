# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_slw —— 局部共享权重的两组权重融合

与 ctsnet_vit128_w2048 唯一差别在融合规则：
    原版： stack(L, M, S) -> mean-score -> softmax(3) -> 三个独立权重加权求和
    本版： 局部组 (M, S) 共用一个权重 w_local，全局 L 单独一个权重 w_global，
           两个权重由 softmax(2) 归一，w_local + w_global = 1

score_local  = mean(x2) 与 mean(x3) 的平均（即 stacked_pair.mean(dim=(-1,-2))）
score_global = mean(x1)
feat = w_global * x1 + w_local * (x2 + x3)

注意：本文件按用户给定代码字面实现，局部组因此获得 2*w_local 的总幅值
（x2、x3 各自乘同一个 w_local）。等幅版本见 ctsnet_vit128_w2048_slw2。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _slw_forward_shared(self, x):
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

    feat_local = (stacked_pair * w_local).sum(dim=1)           # w_local*(x2+x3)
    return w_global.squeeze(1) * x1 + feat_local               # [B,D]


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net._forward_shared = _slw_forward_shared.__get__(net, type(net))
    return net