# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_gate —— x2/x3 逐样本门控融合，再与 ViT 全局支走 ACA

融合规则（用户指定）：
    gate    = Linear(D, 2) + softmax            # 仅 +4098 参数
    w_ms    = gate((x2 + x3) / 2)               # [B,2] 逐样本、随内容变化
    x_local = w2*x2 + w3*x3                     # 局部纹理聚合
    feat    = ACA(x_local, x1)                  # 局部组 vs 全局，沿用 mean-score softmax

与其它变体的关系：
    定版        : ACA(x1,x2,x3) 三支独立竞争
    slw / slw2  : 局部组共用同一个逐样本权重（2 个权重）
    haca        : 局部组内部也走 ACA（两层竞争，无参数）
    gate（本版）: 局部组内部用可学习门控（有参数、逐样本），上层仍是 ACA
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _gated_forward_shared(self, x):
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

    w_ms = self.gate_ms(0.5 * (x2 + x3))          # [B,2]，softmax 已含在 gate 里
    w2, w3 = w_ms[:, 0:1], w_ms[:, 1:2]           # [B,1]
    x_local = w2 * x2 + w3 * x3                    # [B,D]

    stacked = torch.stack([x_local, x1], dim=1)    # [B,2,D]
    attn = F.softmax(stacked.mean(dim=-1), dim=-1).unsqueeze(-1)
    return (stacked * attn).sum(dim=1)             # [B,D]


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.gate_ms = nn.Sequential(nn.Linear(OUT_DIM, 2), nn.Softmax(dim=-1))
    # 初始化为近似等权：小权重 + 零偏置 → w≈(0.5,0.5)，与直接平均的起点接近
    nn.init.normal_(net.gate_ms[0].weight, std=1e-3)
    nn.init.zeros_(net.gate_ms[0].bias)
    net._forward_shared = _gated_forward_shared.__get__(net, type(net))
    return net