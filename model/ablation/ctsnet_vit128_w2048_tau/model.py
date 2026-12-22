# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_tau —— ACA 打分加可学习温度（方案3）

    定版： w = softmax([mean(f1), mean(f2), mean(f3)])
    本版： w = softmax([mean(f1), mean(f2), mean(f3)] / τ),  τ = softplus(log_tau) + 0.05

只有 1 个额外参数。τ<1 让竞争更尖锐（权重更极端、逐样本差异被放大），
τ>1 让权重更平滑（L 支占比回升）。

COEP 实测（定版权重、test 前 8 个 batch）：score = (-0.950, +0.153, +0.157)，
逐样本标准差 (0.065, 0.012, 0.011)。τ=1 时权重 (0.142,0.428,0.430)、逐样本 std 仅
(0.008,0.005,0.006)，即几乎固定；τ=0.5 时为 (0.052,0.472,0.476)，τ=2 时为 (0.223,0.388,0.389)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _tau_forward_shared(self, x):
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

    stacked = torch.stack([x1, x2, x3], dim=1)                    # [B,3,D]
    score = stacked.mean(dim=-1)                                   # [B,3]
    tau = F.softplus(self.log_tau) + 0.05
    attn = F.softmax(score / tau, dim=-1).unsqueeze(-1)            # [B,3,1]
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.log_tau = nn.Parameter(torch.zeros(1))       # τ 初值 = softplus(0)+0.05 ≈ 0.743
    net._forward_shared = _tau_forward_shared.__get__(net, type(net))
    return net