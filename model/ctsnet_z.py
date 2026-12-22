# -*- coding: utf-8 -*-
"""
CTS-Net with Score-Standardized Adaptive Channel Aggregation (ACA-S / "scoz")

与 ctsnetold.py 的差别只有两处，其余逐行保持一致
（融合层无参数，state_dict 键名与 ctsnetold 完全相同，可直接热启动）：

1. 原 `_forward_shared` 里内联的三支融合被封装成 `ACAFusion` 模块（名字不变）；
2. 融合打分先做样本内 z-score：

        s_k = mean_d(x_k)                                   # 分支均值当打分
        z_k = (s_k − mean_j s_j) / (std_j s_j + eps)        # 扣掉三支的固有基线差
        w   = softmax(z / 1.0)                              # 三支尺度竞争权重
        f   = Σ_k w_k · x_k

为什么用 z-score 而不是温度
---------------------------
原 ACA 直接 softmax(mean)，而三支特征均值的"固有基线"差得很远：Gabor 35×35 大核 +
ViT 那一路均值系统性偏小，softmax 于是把它的权重压到 ~0.015，相当于大尺度结构被丢掉。

可学习温度 τ 只能整体调 softmax 的陡峭程度，改不掉"基线偏置"本身，而且单个标量
承载全部平衡信号、梯度稀疏，训练不稳定。z-score 直接把这个公共偏移扣掉，
只保留"本样本内哪一支更突出"，因此：

    * 没有新增参数，state_dict 与 ctsnetold 逐键一致，可从原权重热启动；
    * 权重不再塌陷：Tongji 实测 0.081 / 0.438 / 0.480（原式 0.015 / 0.493 / 0.492）；
    * 本库 EER 0.19 vs 原式 0.51；跨库三库均值 Rank-1 90.15 vs 90.11。

用法
----
    from ctsnet_z import CTSNet, ACAFusion
    model = CTSNet(num_classes=600)
    logits, feat = model(x, labels)          # 训练
    emb = model.get_embedding(x)             # 评测（L2 归一化）
    w   = model.branch_weights(x)            # [B,3] 三支权重

    # 加载消融目录里已训练好的 scoz 权重（参数名做一次映射，strict 可加载）
    ck = torch.load(".../ctsnet_scoz_s0/ckpts/best.pth", map_location="cpu")
    model.load_state_dict(remap_variant_keys(ck["model"]))

对应消融条目：model/ablation/ctsnet_scoz（fusion="scoz"），两者同一算子的两份实现。
"""
import math
import re

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn
from torch.nn import Parameter


class GaborConv2d(nn.Module):
    """
    Learnable Gabor Convolution (LGC) layer.
    Restriction: input channel must be 1.
    """
    def __init__(self, channel_in, channel_out, kernel_size, stride=1, padding=0, init_ratio=1):
        super(GaborConv2d, self).__init__()
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.init_ratio = init_ratio if init_ratio > 0 else 1.0

        self._SIGMA = 9.2 * self.init_ratio
        self._FREQ = 0.057 / self.init_ratio
        self._GAMMA = 2.0

        self.gamma = nn.Parameter(torch.FloatTensor([self._GAMMA]), requires_grad=True)
        self.sigma = nn.Parameter(torch.FloatTensor([self._SIGMA]), requires_grad=True)
        self.theta = nn.Parameter(
            torch.FloatTensor(torch.arange(0, channel_out).float()) * math.pi / channel_out,
            requires_grad=False
        )
        self.f = nn.Parameter(torch.FloatTensor([self._FREQ]), requires_grad=True)
        self.psi = nn.Parameter(torch.FloatTensor([0]), requires_grad=False)
        self.kernel = 0

    def genGaborBank(self, kernel_size, channel_in, channel_out, sigma, gamma, theta, f, psi):
        """Generate learnable Gabor filter bank."""
        xmax = kernel_size // 2
        ymax = kernel_size // 2
        xmin = -xmax
        ymin = -ymax
        ksize = xmax - xmin + 1
        y_0 = torch.arange(ymin, ymax + 1).float()
        x_0 = torch.arange(xmin, xmax + 1).float()

        y = y_0.view(1, -1).repeat(channel_out, channel_in, ksize, 1)
        x = x_0.view(-1, 1).repeat(channel_out, channel_in, 1, ksize)
        x = x.float().to(sigma.device)
        y = y.float().to(sigma.device)

        x_theta = x * torch.cos(theta.view(-1, 1, 1, 1)) + y * torch.sin(theta.view(-1, 1, 1, 1))
        y_theta = -x * torch.sin(theta.view(-1, 1, 1, 1)) + y * torch.cos(theta.view(-1, 1, 1, 1))

        gb = -torch.exp(
            -0.5 * ((gamma * x_theta) ** 2 + y_theta ** 2) / (8 * sigma.view(-1, 1, 1, 1) ** 2)) \
            * torch.cos(2 * math.pi * f.view(-1, 1, 1, 1) * x_theta + psi.view(-1, 1, 1, 1))
        gb = gb - gb.mean(dim=[2, 3], keepdim=True)
        return gb

    def forward(self, x):
        kernel = self.genGaborBank(self.kernel_size, self.channel_in, self.channel_out,
                                   self.sigma, self.gamma, self.theta, self.f, self.psi)
        self.kernel = kernel
        out = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return out


class SELayer(nn.Module):
    def __init__(self, channel, reduction=1):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CompetitiveBlock(nn.Module):
    """
    Competitive Block (CB) = LGC + soft-argmax + PPU downstream conv head.
    If if_second=True, apply two-branch Gabor and concatenate competitive maps.
    """
    def __init__(self, channel_in, n_competitor, ksize, stride, padding,
                 init_ratio=1, o1=32, o2=24, if_second=False):
        super(CompetitiveBlock, self).__init__()
        assert channel_in == 1
        self.if_second = if_second
        self.channel_in = 1
        self.n_competitor = n_competitor
        self.init_ratio = init_ratio
        self.weight_chan = 0.5
        self.weight_spa = (1 - self.weight_chan) / 2

        self.gabor_conv2d_1 = GaborConv2d(
            channel_in=1, channel_out=n_competitor,
            kernel_size=ksize, stride=stride, padding=padding, init_ratio=init_ratio
        )
        self.gabor_conv2d_2 = GaborConv2d(
            channel_in=n_competitor, channel_out=n_competitor,
            kernel_size=ksize, stride=1, padding=ksize // 2, init_ratio=init_ratio
        )
        self.argmax = nn.Softmax(dim=1)
        self.argmax_x = nn.Softmax(dim=2)
        self.argmax_y = nn.Softmax(dim=3)

        self.se1 = SELayer(n_competitor)
        self.se2 = SELayer(n_competitor)

        self.conv1 = nn.Conv2d(n_competitor, o2, 5, 2, 0)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv1_2 = nn.Conv2d(n_competitor, o1, 5, 1, 0)
        self.conv2_2 = nn.Conv2d(o1, o2, 1, 1, 0)

    def forward(self, x):
        x = self.gabor_conv2d_1(x)
        x1_1 = self.argmax(x)
        x1_2 = self.argmax_x(x)
        x1_3 = self.argmax_y(x)
        x_1 = self.weight_chan * x1_1 + self.weight_spa * (x1_2 + x1_3)
        x_1 = self.se1(x_1)
        if self.if_second:
            x = self.gabor_conv2d_2(x)
            x2_1 = self.argmax(x)
            x2_2 = self.argmax_x(x)
            x2_3 = self.argmax_y(x)
            x_2 = self.weight_chan * x2_1 + self.weight_spa * (x2_2 + x2_3)
            x_2 = self.se2(x_2)

            x = self.conv1_2(x_2)
            x = self.maxpool(x)
            x = self.conv2_2(x)
            return x
        x_1 = self.conv1(x_1)
        x_1 = self.maxpool(x_1)
        return x_1


# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class FeedForward(nn.Module):
    """多层感知器（MLP）：LayerNorm → Linear → GELU → Dropout → Linear → Dropout。"""

    def __init__(self, dim, dim_for_mlp, dropout=0.1):
        super(FeedForward, self).__init__()

        self.dim = dim
        self.dim_for_mlp = dim_for_mlp
        self.dropout_rate = dropout

        self.net = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim_for_mlp),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.dim_for_mlp, self.dim),
            nn.Dropout(self.dropout_rate)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """多头自注意力。"""

    def __init__(self, dim, heads, dim_for_head, dropout=0.1):
        super(Attention, self).__init__()

        self.dim = dim
        self.heads = heads
        self.dim_for_head = dim_for_head
        self.dropout_rate = dropout

        self.dim_for_head_inner = self.dim_for_head * self.heads

        self.project_out = not (self.heads == 1 and self.dim_for_head == self.dim)

        self.scale = self.dim_for_head ** -0.5

        self.norm = nn.LayerNorm(self.dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(self.dropout_rate)

        self.to_qkv = nn.Linear(self.dim, self.dim_for_head_inner * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(self.dim_for_head_inner, self.dim),
            nn.Dropout(self.dropout_rate)
        ) if self.project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    """Transformer 编码器（Pre-LN 残差结构）。"""

    def __init__(self, dim, depth, heads, dim_for_head, dim_for_mlp, dropout=0.1):
        super(Transformer, self).__init__()

        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.dim_for_head = dim_for_head
        self.dim_for_mlp = dim_for_mlp
        self.dropout_rate = dropout

        self.norm = nn.LayerNorm(self.dim)

        self.layers = nn.ModuleList([])
        for _ in range(self.depth):
            self.layers.append(nn.ModuleList([
                Attention(heads=self.heads, dim=self.dim, dim_for_head=self.dim_for_head,
                          dropout=self.dropout_rate),
                FeedForward(dim=self.dim, dim_for_mlp=self.dim_for_mlp, dropout=self.dropout_rate)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class ViT(nn.Module):
    """轻量 ViT：(b c h w) → patch 序列 → Transformer，返回全部 token（不池化、不用 cls token）。"""

    def __init__(self, *, image_size, patch_size, channels, num_classes, depth, heads,
                 dim, dim_for_head, dim_for_mlp, pool='cls', dropout=0.1, emb_dropout=0.1):
        super(ViT, self).__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.num_classes = num_classes
        self.depth = depth
        self.heads = heads
        self.dim = dim
        self.dim_for_head = dim_for_head
        self.dim_for_mlp = dim_for_mlp
        self.pool = pool
        self.dropout_rate = dropout
        self.emb_dropout_rate = emb_dropout

        self.image_height, self.image_width = pair(self.image_size)
        self.patch_height, self.patch_width = pair(self.patch_size)

        assert (self.image_height % self.patch_height == 0
                and self.image_width % self.patch_width == 0), \
            'Image dimensions must be divisible by the patch size.'

        self.num_patches = (self.image_height // self.patch_height) * \
                           (self.image_width // self.patch_width)
        self.patch_dim = self.channels * self.patch_height * self.patch_width

        assert self.pool in {'cls', 'mean'}, 'pool type must be either cls or mean'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)',
                      p1=self.patch_height, p2=self.patch_width),
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim, self.dim),
            nn.LayerNorm(self.dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, self.dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim))
        self.dropout = nn.Dropout(self.emb_dropout_rate)

        self.transformer = Transformer(depth=self.depth, heads=self.heads, dim=self.dim,
                                       dim_for_head=self.dim_for_head, dim_for_mlp=self.dim_for_mlp,
                                       dropout=self.dropout_rate)

        self.to_latent = nn.Identity()

    def forward(self, feature_tensor):
        feature_tensor_for_vit = self.to_patch_embedding(feature_tensor)
        b, n, _ = feature_tensor_for_vit.shape
        # 不使用 cls token，直接送全部 patch token
        feature_tensor_for_vit = feature_tensor_for_vit + self.pos_embedding[:, :n]
        feature_tensor_for_vit = self.dropout(feature_tensor_for_vit)
        feature_tensor_for_vit = self.transformer(feature_tensor_for_vit)
        return self.to_latent(feature_tensor_for_vit)


class ArcMarginProduct(nn.Module):
    """
    ArcFace margin classification head.
    During training: requires label and computes angular margin logits.
    During inference: returns scaled cosine similarity without margin.
    """
    def __init__(self, in_features, out_features, s=30.0, m=0.50, easy_margin=False):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, input, label=None):
        if self.training:
            assert label is not None
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
            phi = cosine * self.cos_m - sine * self.sin_m
            if not self.easy_margin:
                phi = torch.where(cosine > self.th, phi, cosine - self.mm)
            else:
                phi = torch.where(cosine > 0, phi, cosine)
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, label.view(-1, 1).long(), 1)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            output *= self.s
        else:
            assert label is None
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            output = self.s * cosine
        return output


# ----------------------------------------------------------------------------
# 封装：自适应通道聚合 ACA（本文件里策略 = 打分 z-score，scoz）
# ----------------------------------------------------------------------------
class ACAFusion(nn.Module):
    """
    Adaptive Channel Aggregation（ACA）—— 本文件采用的打分策略：score z-score。

    名字沿用 ACA，算子内部的做法在这里说明白：

        s_k = (1/D) Σ_d x_{k,d}                              # 第 k 支特征均值当打分（D=1024）
        z_k = (s_k − mean_j s_j) / (std_j s_j + eps)         # ← 本策略：样本内标准化
        w   = softmax(z / τ),  τ = 1                         # 三支尺度竞争权重
        f   = Σ_k w_k · x_k                                  # 融合特征

    【策略说明】原 ACA 直接 softmax(mean)，而三支特征均值的固有基线差得很远
    （Gabor 35×35 大核 + ViT 那一路偏小），权重会被压到 ~0.015。这里在 softmax
    之前先对三支打分做样本内 z-score，把公共偏移扣掉，只保留"本样本内哪一支更突出"。

    代价为零：特征怎么算、权重怎么用、参数量（0 个）全都不变，state_dict 与
    ctsnetold 逐键兼容，可从原权重热启动。

    注意 std 用的是 torch 默认（unbiased=True），与 model/base.py 里 fusion="scoz"
    的 ScoreZFusion 完全一致，两边训练出来的权重才能对得上。

    `_w` 缓存最近一次前向的权重（detach），评测/可视化直接读，不参与梯度。
    """

    def __init__(self, num_branches=3, tau=1.0, eps=1e-5):
        super(ACAFusion, self).__init__()
        self.num_branches = num_branches
        self.tau = float(tau)          # 温度固定为 1，留参数只为和 ACA 形式对齐
        self.eps = float(eps)          # 防止 std=0（三支打分完全相同时）
        self.register_buffer("_w", torch.full((1, num_branches), 1.0 / num_branches),
                             persistent=False)

    def forward(self, stacked):
        """stacked: [B,K,D] → [B,D]；同时把 [B,K] 权重写进 self._w。"""
        score = stacked.mean(dim=-1)                                            # [B,K] 打分
        # ↓ 本策略的核心一步：样本内 z-score，扣掉三支的固有基线差
        z = (score - score.mean(dim=-1, keepdim=True)) / \
            (score.std(dim=-1, keepdim=True) + self.eps)                        # [B,K]
        w = F.softmax(z / self.tau, dim=-1)                                     # [B,K] 竞争权重
        self._w = w.detach()
        return (stacked * w.unsqueeze(-1)).sum(dim=1)                            # [B,D] 加权融合


class CTSNet(nn.Module):
    """
    CTS-Net：CB1 // CB2 // CB3 + ViT(L 支) + FC ×3 + ACA(scoz) 融合 + ArcFace。

    相对 ctsnetold.py：三支融合改为 `self.fusion`（ACAFusion，内部打分做 z-score），
    其余结构与参数形状完全不变，参数量 46.499M。
    """

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        self.cb1 = CompetitiveBlock(channel_in=1, n_competitor=9, ksize=35, stride=3,
                                    padding=0, init_ratio=1)
        self.cb2 = CompetitiveBlock(channel_in=1, n_competitor=36, ksize=17, stride=3,
                                    padding=0, init_ratio=0.5, if_second=True)
        self.cb3 = CompetitiveBlock(channel_in=1, n_competitor=18, ksize=7, stride=3,
                                    padding=0, init_ratio=0.25, if_second=True)

        self.vit1 = ViT(
            image_size=7, patch_size=1, channels=24, num_classes=num_classes,
            depth=2, heads=16, dim=512, dim_for_head=64, dim_for_mlp=384,
            dropout=0.1, emb_dropout=0.1
        )

        self.fc1 = nn.Linear(25088, 1024)
        self.fc2 = nn.Linear(6936, 1024)
        self.fc3 = nn.Linear(7776, 1024)

        self.fusion = ACAFusion(num_branches=3, tau=1.0)

        self.drop = nn.Dropout(p=0.25)
        self.arclayer = ArcMarginProduct(1024, num_classes, s=30, m=0.5, easy_margin=False)

    def _forward_shared(self, x):
        """三支特征提取 + ACA-S 融合，返回融合后的原始特征（未归一化、未 dropout）。"""
        x1_1 = self.cb1(x)
        x2 = self.cb2(x)
        x3 = self.cb3(x)

        x3 = x3.view(x3.shape[0], -1)
        x2 = x2.view(x2.shape[0], -1)

        # CB1 特征图进 ViT（7×7 token），再展平
        x1_1 = self.vit1(x1_1)
        x1_1 = x1_1.view(x1_1.shape[0], -1)

        x1 = self.fc1(x1_1)
        x2 = self.fc2(x2)
        x3 = self.fc3(x3)

        stacked = torch.stack([x1, x2, x3], dim=1)   # [B,3,1024]
        return self.fusion(stacked)

    def forward(self, x, labels=None):
        """训练/推理：返回 ArcFace logits 与原始特征。"""
        feat = self._forward_shared(x)
        feat = self.drop(feat)
        logits = self.arclayer(feat, labels)
        return logits, feat

    def get_embedding(self, x):
        """评测接口：L2 归一化 embedding。"""
        with torch.no_grad():
            feat = self._forward_shared(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat

    def branch_weights(self, x):
        """[B,3] 三支融合权重（可视化用）。"""
        self._forward_shared(x)
        return self.fusion._w

    def tau(self):
        """兼容旧接口：本方案温度固定为 1，直接返回 self.fusion.tau。"""
        return self.fusion.tau


def remap_variant_keys(state_dict):
    """
    把 model/base.py 的 CTSVariant（ablation 目录那套）权重名换成旧式命名：

        blocks.0.* / blocks.1.* / blocks.2.*  →  cb1.* / cb2.* / cb3.*
        vit.*                                 →  vit1.*
        fcs.0.* / fcs.1.* / fcs.2.*           →  fc1.* / fc2.* / fc3.*

    结构、形状完全一致，只是子模块名不同；映射完即可 load_state_dict(strict=True)。
    """
    out = {}
    for k, v in state_dict.items():
        nk = re.sub(r"^blocks\.(\d+)\.", lambda m: "cb%d." % (int(m.group(1)) + 1), k)
        if nk.startswith("vit."):
            nk = "vit1." + nk[len("vit."):]
        nk = re.sub(r"^fcs\.(\d+)\.", lambda m: "fc%d." % (int(m.group(1)) + 1), nk)
        out[nk] = v
    return out


if __name__ == "__main__":
    from pathlib import Path

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    model = CTSNet(num_classes=600).to(DEVICE)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"params = {n_param / 1e6:.3f} M    tau = {model.tau():.1f}")

    model.train()
    dummy_img = torch.randn(4, 1, 128, 128).to(DEVICE)
    dummy_labels = torch.randint(0, 600, (4,)).to(DEVICE)

    logits, feat_raw = model(dummy_img, dummy_labels)
    print(f"train  logits {tuple(logits.shape)}  feat {tuple(feat_raw.shape)}")

    w = model.branch_weights(dummy_img)
    print(f"branch weights (sample0): {[round(v, 3) for v in w[0].tolist()]}")

    model.eval()
    emb = model.get_embedding(dummy_img)
    print(f"eval   emb {tuple(emb.shape)}  L2 norm(sample0) = {emb[0].norm().item():.4f}")

    # 自检：加载训练好的 scoz 权重，确认键名完全对得上（融合层无参数）
    ckpt = (Path(__file__).resolve().parent
            / "ablation" / "ctsnet_scoz" / "weights" / "Tongji_weights"
            / "ctsnet_scoz_s0" / "ckpts" / "best.pth")
    if ckpt.exists():
        meta = torch.load(ckpt, map_location="cpu")
        sd = meta["model"] if isinstance(meta, dict) and "model" in meta else meta
        sd = remap_variant_keys(sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[ckpt] {ckpt.name}: missing={len(missing)} unexpected={len(unexpected)}"
              f"  epoch={meta.get('epoch', '-')}  best_val_acc={meta.get('best_val_acc', '-')}")
        if not missing and not unexpected:
            print("       权重与 ablation/ctsnet_scoz 完全对齐（strict 可加载）")
            w = model.branch_weights(dummy_img)
            print(f"       加载后权重 (sample0): {[round(v, 3) for v in w[0].tolist()]}")
    else:
        print(f"[ckpt] 未找到 {ckpt}")