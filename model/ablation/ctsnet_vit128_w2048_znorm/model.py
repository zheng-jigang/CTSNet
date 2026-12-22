# -*- coding: utf-8 -*-
"""ctsnet_vit128_w2048_znorm —— 主分支 Z 归一化 + 三分支拼接后线性映射（2026-12-18 定版改向）

相对 taub3（score-softmax + 温度+偏置）的结构差异，逐条对应纪要：

1. 主分支（L，ViT 支）Z 归一化
       f_L ← (f_L − mean_d f_L) / (std_d f_L + 1e-5)      # 逐样本、跨 2048 维
   作用：把 L 支的直流电平与幅值整体拉到零均值单位方差，消掉
   ‖f_L‖=113.4 vs ‖f_M‖=7.66 的 14.8 倍幅值差，competition 不再被幅值主导。

2. 三分支各用独立线性层，拼接后再经线性层映射到输出维度
       f_L, f_M, f_S = fc1(·), fc2(·), fc3(·)              # 各自独立，宽度 2048
       z = [f_Lz ; f_M ; f_S]                              # 6144
       z = fuse(z)                                          # Linear(6144→2048)
   即用「显式拼接 + 线性混合」替代原来的 softmax 打分加权求和；
   原 softmax(stacked·w) 的凸组合被去掉，融合向量不再受 Σa_k=1 约束。

参数量：三个 fc 不变，新增 fuse = 6144×2048 + 2048 ≈ 12.60M，
        总参数 45.57M → ≈58.2M（仍低于 CCNet 63.54M）。

自检
----
    python -c "import model.ablation.ctsnet_vit128_w2048_znorm as m; \
               net=m.build(600); import torch; print(net(torch.zeros(2,1,128,128))[0].shape)"
"""
import torch
import torch.nn as nn

import model.ablation.ctsnet_vit128.model as _base

OUT_DIM = 2048
VIT_DIM = _base.VIT_DIM
EPS = 1e-5

# 主分支是否做 Z 归一化（消融用：False 即「拼接+线性、但不归一」）
Z_NORM = True


def _znorm_forward(self, x):
    x1 = self.cb1(x)
    x2 = self.cb2(x)
    x3 = self.cb3(x)

    x2 = x2.view(x2.shape[0], -1)
    x3 = x3.view(x3.shape[0], -1)

    x1 = self.vit1(x1)
    x1 = x1.view(x1.shape[0], -1)

    f1 = self.fc1(x1)                                              # [B,2048] 主分支
    f2 = self.fc2(x2)
    f3 = self.fc3(x3)

    if getattr(self, "z_norm", Z_NORM):
        mu = f1.mean(dim=-1, keepdim=True)
        sd = f1.std(dim=-1, unbiased=False, keepdim=True)
        f1 = (f1 - mu) / (sd + EPS)                                 # 逐样本 Z 归一化

    z = torch.cat([f1, f2, f3], dim=-1)                            # [B, 3*2048]
    return self.fuse(z)                                             # [B, 2048]


def build(num_classes, z_norm=None):
    _base.OUT_DIM = OUT_DIM
    net = _base.build(num_classes)
    net.z_norm = Z_NORM if z_norm is None else bool(z_norm)
    net.fuse = nn.Linear(3 * OUT_DIM, OUT_DIM)
    nn.init.kaiming_normal_(net.fuse.weight, mode="fan_out", nonlinearity="linear")
    nn.init.zeros_(net.fuse.bias)
    net._forward_shared = _znorm_forward.__get__(net, type(net))
    return net


if __name__ == "__main__":
    net = build(600)
    y, f = net(torch.zeros(2, 1, 128, 128))
    print("logits", tuple(y.shape), "feat", tuple(f.shape),
          f"params={sum(p.numel() for p in net.parameters())/1e6:.2f}M",
          "z_norm=", net.z_norm)