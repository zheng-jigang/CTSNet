# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_l2 —— L2 范数打分替代特征均值打分（三支各自竞争）

与定版唯一差别：ACA 的分数由 mean_d(f) 换成 ‖f‖₂：
    定版： w = softmax([mean(f1), mean(f2), mean(f3)])
    本版： w = softmax([‖f1‖, ‖f2‖, ‖f3‖])

动机：mean_d(f) 会被各支直流偏置绑架（COEP 上实测 mean(f_L)=-0.95、mean(f_M)=+0.15），
而 L2 范数对常数偏置不敏感，衡量的是特征能量。
注意 τ=1 原样使用，未做温度缩放：‖f_L‖≈60 而 ‖f_M‖≈10、‖f_S‖≈9，softmax 可能直接饱和。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _l2_forward_shared(self, x):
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

    stacked = torch.stack([x1, x2, x3], dim=1)                 # [B,3,D]
    score = stacked.norm(p=2, dim=-1)                          # [B,3] 能量打分
    attn = F.softmax(score, dim=-1).unsqueeze(-1)               # [B,3,1]
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net._forward_shared = _l2_forward_shared.__get__(net, type(net))
    return net