# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_lgn —— 局部/全局两组权重，且两组先按逐样本 L2 幅值对齐

动机（由 _probe_weights.py 在 COEP 上实测）：
    定版 checkpoint 的三支特征幅值极不对等 —— ‖f_L‖≈60.4，‖f_M‖≈9.9，‖f_S‖≈9.0，
    且 mean_d(f_L)≈-0.95 为负、M/S≈+0.15 为正。于是 softmax(mean) 只给 L 0.14 的权重，
    但 0.14×60.4≈8.5 仍大于 0.43×9.9≈4.2，融合向量在幅值上其实由 L 主导（≈51%）。
    任何“局部组先平均、再与 L 竞争”的两级方案都会把局部组幅值砍半，
    L 的幅值占比因此升到≈68%，跨库掉约 1 点（haca 78.87/7.84、slw2 78.82/7.84）。

本方案把“局部 vs 全局”的比较放到对齐后的尺度上：
    loc   = (x2 + x3) / 2                     # M、S 先等权融合成本地组
    s     = (‖loc‖ + ‖x1‖) / 2                 # 逐样本共同尺度
    loc_e = loc / ‖loc‖ * s ,  g_e = x1 / ‖x1‖ * s
    [w_local, w_global] = softmax([mean(loc_e), mean(g_e)])   # 两组各一个分数
    feat  = w_local * loc_e + w_global * g_e
两组幅值相同，权重完全由“直流电平 + 方向”决定，不再被 L 的 6 倍范数绑架。
"""
import torch
import torch.nn.functional as F

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM


def _lgn_forward_shared(self, x):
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

    loc = 0.5 * (x2 + x3)                                       # [B,D] 局部组
    n_loc = loc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n_g = x1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = 0.5 * (n_loc + n_g)                                 # [B,1] 逐样本共同尺度

    loc_e = loc / n_loc * scale
    g_e = x1 / n_g * scale

    score = torch.stack([loc_e.mean(dim=-1), g_e.mean(dim=-1)], dim=-1)   # [B,2]
    w = F.softmax(score, dim=-1)
    return w[:, 0:1] * loc_e + w[:, 1:2] * g_e                  # [B,D]


def build(num_classes):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net._forward_shared = _lgn_forward_shared.__get__(net, type(net))
    return net