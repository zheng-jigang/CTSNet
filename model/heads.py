# -*- coding: utf-8 -*-
"""
统一的 ArcFace 头（全项目唯一一份实现 + 唯一一组超参）

为什么集中到一处
----------------
审稿人 2/3/4 都质疑“对比数字来自各自不同的复现”。分类头如果各模型各写一份，
哪怕超参写成一样，也没法证明训练目标真的同源。这里把它们收成一份：

    ARCFACE_CFG = {"s": 30.0, "m": 0.50, "easy_margin": False}

参与比较的所有模型（CTSNet 及其 8 组阶数消融、6 种融合消融、CO3Net、CCNet、
CompNet、SF2Net、ResNet18、VGG16）都从 make_arcface() 取头，只允许 embedding
维度随架构不同（in_features），s / m / easy_margin 一律取全局配置。

自检：
    python test/check_heads.py      # 打印每个模型的头配置并断言 s/m/easy_margin 一致
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

# 全局唯一的 ArcFace 超参；训练脚本、评测脚本、各模型都读这一处
ARCFACE_CFG = {
    "s": 30.0,          # 缩放因子
    "m": 0.50,          # 角度间隔（弧度）
    "easy_margin": False,
}


class ArcMarginProduct(nn.Module):
    """大间隔角度距离分类头（arcface-pytorch 的经典实现）。

    训练：需要 label，返回带角度间隔的缩放 logits；
    推理：不给 label，返回 s·cos(θ)，可直接取 argmax 做识别。
    """

    def __init__(self, in_features, out_features,
                 s=ARCFACE_CFG["s"], m=ARCFACE_CFG["m"],
                 easy_margin=ARCFACE_CFG["easy_margin"]):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, input, label=None):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        if self.training:
            assert label is not None, "训练阶段必须提供 label"
            sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
            phi = cosine * self.cos_m - sine * self.sin_m
            if self.easy_margin:
                phi = torch.where(cosine > 0, phi, cosine)
            else:
                phi = torch.where(cosine > self.th, phi, cosine - self.mm)
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, label.view(-1, 1).long(), 1)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            return output * self.s
        return self.s * cosine

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"s={self.s}, m={self.m}, easy_margin={self.easy_margin}")


def make_arcface(in_features: int, num_classes: int, **overrides) -> ArcMarginProduct:
    """按全局配置建头；只允许改 in_features/num_classes，超参禁止逐模型覆盖。"""
    unknown = set(overrides) - set(ARCFACE_CFG)
    if unknown:
        raise TypeError(f"不允许逐模型修改 ArcFace 超参：{sorted(unknown)}，"
                        f"统一在 heads.ARCFACE_CFG 里改")
    cfg = dict(ARCFACE_CFG)
    cfg.update(overrides)
    return ArcMarginProduct(in_features, num_classes, **cfg)


def head_signature(head: nn.Module) -> dict:
    """取头的关键字段，自检与写论文表格用。"""
    return {
        "s": float(head.s),
        "m": float(getattr(head, "m", float("nan"))),
        "easy_margin": bool(head.easy_margin),
        "in_features": int(head.in_features),
        "out_features": int(head.out_features),
    }


def is_uniform(head: nn.Module) -> bool:
    """该头是否与全局配置一致。"""
    sig = head_signature(head)
    return (sig["s"] == ARCFACE_CFG["s"]
            and sig["m"] == ARCFACE_CFG["m"]
            and sig["easy_margin"] == ARCFACE_CFG["easy_margin"])