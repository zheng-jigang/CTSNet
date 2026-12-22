# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_taug —— 逐支仿射（缩放 γ + 偏移 b），即"分布"层面的改造

    tau ： w = softmax( s / τ )                τ 是三支共享的一个标量（只改锐度）
    taub： w = softmax( s / τ + b )            b 只平移各支中心，不动宽度
    taug： w = softmax( γ_k · s_k + b_k )      γ_k 逐支缩放、b_k 逐支偏移

为什么必须给 γ：三支打分分布形状本来就不同。COEP 实测
    mean = (−1.086, +0.106, +0.124)，逐样本 std ≈ (0.065, 0.012, 0.011)
ViT 支既中心最低、又比 M/S 宽 5 倍。共享的 1/τ 只能整体乘一个数，
没法"压窄 L 的同时不动 M/S"；γ_k 才能各支单独改形状，b_k 再挪中心。

初始化：γ_k ≡ 1/τ0（τ0 = softplus(0)+0.05 ≈ 0.743 → γ0 ≈ 1.3459），b_k ≡ 0，
因此训练起点与 tau 版逐位等价，只多出"各支可以不一样"这一层自由度。
参数量：γ(3) + b(3) = 6，相对 tau 版 +5（相对 ACA 基线 +6）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM

TAU0 = 0.743                      # softplus(0) + 0.05
GAMMA0 = 1.0 / TAU0               # ≈ 1.3459


def _taug_forward_shared(self, x):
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
    score = stacked.mean(dim=-1)                                    # [B,3]
    gamma = self.log_gamma.clamp(-4.0, 4.0).exp()                   # [3]，逐支缩放
    logits = score * gamma.view(1, 3) + self.aca_bias.view(1, 3)    # [B,3]
    attn = F.softmax(logits, dim=-1).unsqueeze(-1)
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.log_gamma = nn.Parameter(torch.full((3,), math.log(GAMMA0)))
    net.aca_bias = nn.Parameter(torch.zeros(3))
    net._forward_shared = _taug_forward_shared.__get__(net, type(net))
    return net