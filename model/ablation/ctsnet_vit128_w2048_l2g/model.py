# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_l2g —— L2 能量打分 + 局部组共享权重

两组权重、L2 打分版本：
    score_local  = (‖x2‖ + ‖x3‖) / 2      # 局部组一个分数
    score_global = ‖x1‖                    # 全局 ViT 支一个分数
    [w_local, w_global] = softmax([score_local, score_global])
    feat = w_global * x1 + w_local * (x2 + x3)

与 ctsnet_vit128_w2048_slw 的唯一差别：打分从 mean_d 换成 L2 范数（不受直流偏置影响）。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _l2g_forward_shared(self, x):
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

    pair = torch.stack([x2, x3], dim=1)                        # [B,2,D]
    score_local = pair.norm(p=2, dim=-1).mean(dim=-1)          # [B]
    score_global = x1.norm(p=2, dim=-1)                        # [B]

    score = torch.stack([score_local, score_global], dim=-1)   # [B,2]
    w = F.softmax(score, dim=-1)                               # [B,2]
    return w[:, 1:2] * x1 + (pair * w[:, 0:1, None]).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net._forward_shared = _l2g_forward_shared.__get__(net, type(net))
    return net