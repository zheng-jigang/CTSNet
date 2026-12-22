# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_taub —— 可学习温度 + 可学习分支偏置（tau + bias）

    tau 版： w = softmax( s / τ )
    本版：   w = softmax( s / τ + b ),  τ = softplus(log_tau) + 0.05,  b ∈ R^3

s_k = mean_d(f_k)，三支（L=ViT / M / S）。

τ 只调“分数之间的相对差距”（竞争尖锐度），对三支是同一把尺子；
b 是各支自己的打分基线，能单独把某一支整体抬高/压低，
用来修正 ViT 支均值天然偏低（≈ −0.95，而 M/S ≈ +0.15）这种“基线偏移”，
这是单靠 τ 做不到的（τ 只缩放差距、不平移中心）。

b 初值全 0 → 训练起点与 tau 版逐位等价，两组对比只差这 3 个标量。
参数量：log_tau(1) + b(3) = 4（其余与 ctsnet_vit128_w2048 完全一致）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _taub_forward_shared(self, x):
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
    tau = F.softplus(self.log_tau) + 0.05
    logits = score / tau + self.aca_bias.view(1, 3)                 # [B,3]
    attn = F.softmax(logits, dim=-1).unsqueeze(-1)                  # [B,3,1]
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.log_tau = nn.Parameter(torch.zeros(1))        # τ 初值 = softplus(0)+0.05 ≈ 0.743
    net.aca_bias = nn.Parameter(torch.zeros(3))       # 三支打分基线偏移，初值 0
    net._forward_shared = _taub_forward_shared.__get__(net, type(net))
    return net