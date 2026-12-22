# -*- coding: utf-8 -*-
"""ctsnet_aln —— ViT 输出先线性对齐到 cb2/cb3 的分布，再走原版 ACA

问题：原版 ACA 的 score = mean_d(f_k)，比的是特征直流电平。
      L 支 fc1 = Linear(25088,1024)（fan-in 是 M/S 的 3.6 倍），实测
      mean_d(f_L) = −3.436，而 mean_d(f_M)=+0.056、mean_d(f_S)=+0.055，
      差 3.49 → softmax 后 L 永久停在 w≈0.015。

做法：只对 L 支输出加一层逐维线性对齐
          f_L' = f_L * s + b,   s = σ_ref/σ_L,  b = μ_ref − μ_L·s
      其中 μ_ref、σ_ref 取 M/S 两支逐维统计量的平均（也就是"cb2/cb3 的分布"）。
      对齐后 mean_d(f_L') ≈ +0.0558，与 M/S 齐平，ACA 的打分不再是"谁偏置大谁输"。
      s、b 都是可学习参数（各 1024 个），初值来自实测统计，训练中会自己微调。
      M、S 两支保持原样不动 —— 它们是参照分布。

参数量：比 ctsnet_orig 多 2048（scale 1024 + shift 1024）。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = next(p for p in Path(__file__).resolve().parents if (p / "base.py").exists())
sys.path.insert(0, str(_BASE))
from ctsnetold import CTSNet   # noqa: E402

_INIT = Path(__file__).resolve().parent / "align_init.pt"


class CTSNetAln(CTSNet):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        st = torch.load(_INIT, map_location="cpu")
        self.aln_scale = nn.Parameter(st["scale"].float().clone())
        self.aln_shift = nn.Parameter(st["shift"].float().clone())

    def _forward_shared(self, x):
        x1_1 = self.cb1(x)
        x2 = self.cb2(x)
        x3 = self.cb3(x)

        x3 = x3.view(x3.shape[0], -1)
        x2 = x2.view(x2.shape[0], -1)

        x1_1 = self.vit1(x1_1)
        x1_1 = x1_1.view(x1_1.shape[0], -1)

        x1 = self.fc1(x1_1)
        x1 = x1 * self.aln_scale + self.aln_shift      # ← 线性对齐到 cb2/cb3 的分布
        x2 = self.fc2(x2)
        x3 = self.fc3(x3)

        stacked = torch.stack([x1, x2, x3], dim=1)     # [B,3,1024]
        score = stacked.mean(dim=-1)                   # 原版 ACA 打分
        attn = F.softmax(score, dim=-1).unsqueeze(-1)
        self._w = attn.squeeze(-1).detach()
        return (stacked * attn).sum(dim=1)

    def branch_weights(self, x):
        self._forward_shared(x)
        return self._w


def build(num_classes):
    return CTSNetAln(num_classes)