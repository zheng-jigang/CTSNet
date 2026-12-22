# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_taub2 —— 可学习温度 + 可学习偏置（偏置给先验初值）

    定版： w = softmax([mean(f1), mean(f2), mean(f3)])
    taub： w = softmax( s / τ + b ),  b 初值 0   → 学到的 b 只有 ≈(−0.03, +0.02, +0.03)
    taub2： w = softmax( s / τ + b ),  b 初值 (−0.20, +0.10, +0.10)

为什么给初值：COEP 上三支打分均值是 (−1.086, +0.106, +0.124)，L 支天然低 1.2，
τ 只能整体缩放这个差距，管不了“某一支基线偏低”这件事。b 就是补这个的。
把 b 清零起步时，梯度只把它推到 0.03 量级（再大损失也不敏感），等于没动；
按 "L 略降、M/S 略升" 的先验给个 −0.2/+0.1/+0.1 的起点，b 从有用区间开始继续学。

参数量：log_tau(1) + b(3) = 4，与 taub 完全一致，只有初值不同。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM

B0 = (-0.20, 0.10, 0.10)     # L 略降、M/S 略升


def _taub2_forward_shared(self, x):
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

    stacked = torch.stack([x1, x2, x3], dim=1)                     # [B,3,D]
    score = stacked.mean(dim=-1)
    tau = F.softplus(self.log_tau) + 0.05
    logits = score / tau + self.aca_bias.view(1, 3)
    attn = F.softmax(logits, dim=-1).unsqueeze(-1)
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.log_tau = nn.Parameter(torch.zeros(1))                      # τ 初值 ≈ 0.743
    net.aca_bias = nn.Parameter(torch.tensor(B0, dtype=torch.float32))
    net._forward_shared = _taub2_forward_shared.__get__(net, type(net))
    return net