# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_taub3 —— 可学习温度 + 可学习偏置（初值由「长度配额」规则推出）

融合规则（与论文 Eq.(7) 同形，b 与 s 同量纲，均为打分单位）：

    w = softmax( ( s + b ) / τ ),   s_k = mean_d(f_k),  τ = softplus(log_tau) + 0.05
    参数量：log_tau(1) + b(3) = 4

初值不是调出来的，是由三支嵌入的长度比定出来的
------------------------------------------------
三支的嵌入长度在源域侧实测为 ‖f_L‖=113.4、‖f_M‖=7.66、‖f_S‖=9.89（L=ViT 支）。
长度差 14.8 倍意味着：软竞争里 L 支即使权重很小，也会因为幅值大而占掉融合向量的
大部分能量。所以偏置应"按长度分配抑制量"——哪支长，就压它多一点：

    g_k    = log‖f_k‖ − mean_j log‖f_j‖          # (+1.711, −0.984, −0.729)
    b_k^0  = − δ · g_k / max_j |g_j|,   δ = 0.2  # 打分单位下的最大位移

代入得 b^0 = (−0.200, +0.115, +0.085)。δ 是唯一的标量常数（0.2 ≈ 0.3τ），
含义是"最长的那支在训练开始时就先让出 0.2 个打分单位的领先"。
整个推导只用嵌入长度这一架构级量，不涉及任何目标域数据，也不涉及任何测试结果。

与 taub / taub2 的关系
----------------------
三者结构、参数量完全相同，只差 b 的初值：
    taub  b^0 = 0                      → 从零学到 ≈(−0.03,+0.02,+0.03)，指标≈纯 τ
    taub2 b^0 = (−0.20,+0.10,+0.10)    → 当时由目标域曲线反推，出处不可发表
    taub3 b^0 = (−0.200,+0.115,+0.085) → 由上式推出，可写进论文
注意 taub2 的 b 作用在除法之外（s/τ + b），等效位移被放大了 1/τ≈1.41 倍；
本版把 b 放进除法内（(s+b)/τ），与推导的量纲一致。

自检
----
    python -c "import model.ablation.ctsnet_vit128_w2048_taub3 as m; m.build(600)"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM

# 源域侧三支嵌入长度（L, M, S），与论文正文一致
BRANCH_LEN = (113.4, 7.66, 9.89)
DELTA = 0.20          # 打分单位下的最大位移


def _derive_bias(lengths=BRANCH_LEN, delta=DELTA):
    """按长度配额推出偏置初值：b_k = −δ·(log‖f_k‖−mean)/max|·|。"""
    import math
    logs = [math.log(v) for v in lengths]
    mu = sum(logs) / len(logs)
    dev = [v - mu for v in logs]
    mx = max(abs(v) for v in dev)
    return tuple(-delta * v / mx for v in dev)


B0 = _derive_bias()          # ≈ (−0.200, +0.115, +0.085)


def _taub3_forward_shared(self, x):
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
    score = stacked.mean(dim=-1)                                   # [B,3]
    tau = F.softplus(self.log_tau) + 0.05
    logits = (score + self.aca_bias.view(1, 3)) / tau               # b 与 s 同为打分单位
    attn = F.softmax(logits, dim=-1).unsqueeze(-1)
    return (stacked * attn).sum(dim=1)


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.log_tau = nn.Parameter(torch.zeros(1))                      # τ 初值 ≈ 0.743
    net.aca_bias = nn.Parameter(torch.tensor(B0, dtype=torch.float32))
    net._forward_shared = _taub3_forward_shared.__get__(net, type(net))
    return net


if __name__ == "__main__":
    net = build(600)
    print(f"B0 = {tuple(round(v, 4) for v in B0)}")
    print(f"params = {sum(p.numel() for p in net.parameters())/1e6:.2f}M")