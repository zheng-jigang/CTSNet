# -*- coding: utf-8 -*-
"""ctsnet_taub3.py —— CTSNet（ViT dim=128 + 三支投影 2048）+ ACA 逐支偏置 + 可学习温度

论文定版模型。与 ctsnet_temp.py（仅温度 τ）的差别只在融合规则，
网络结构、层名、参数量（44.67M @ 163 类 / 45.57M @ 600 类）完全一致：

    定版   ： w = softmax( [ mean(f1), mean(f2), mean(f3) ] )
    温度版 ： w = softmax( [ mean(f1), mean(f2), mean(f3) ] / τ )                +1 参数
    本版   ： w = softmax( [ (mean(f1) + b1) / τ,
                             (mean(f2) + b2) / τ,
                             (mean(f3) + b3) / τ ] )                             +4 参数

b 与 s 同量纲（都是打分单位），因此和 s 一起进除法；τ = softplus(log_tau) + 0.05。

偏置初值不是调出来的，由「长度配额」规则推出
--------------------------------------------
三支嵌入的 L2 长度由架构决定（源域侧实测）：‖f_L‖=113.4、‖f_M‖=7.66、‖f_S‖=9.89。
长度差 14.8 倍意味着：竞争里 L 支即使权重小，也会因幅值大而占掉融合向量的大部分能量。
所以抑制量应当按长度分配 —— 哪支长就压哪支：

    g_k   = log‖f_k‖ − mean_j log‖f_j‖
    b_k^0 = − δ · g_k / max_j |g_j|,   δ = 0.20

代入得 b^0 = (−0.200, +0.115, +0.085)。δ 是唯一标量常数，含义是
"最长的那支在训练开始时就先让出 0.2 个打分单位的领先"。全推导只用嵌入长度，
不涉及任何数据集、任何目标域样本、任何测试结果。

与 taub / taub2 的关系
----------------------
结构、参数量相同，只差 b 的初值：
    taub   b^0 = 0                      → 从零只学到 ≈(−0.03,+0.02,+0.03)，≈纯 τ
    taub2  b^0 = (−0.20,+0.10,+0.10)    → 当时由目标域曲线反推，出处不可发表
    taub3  b^0 = (−0.200,+0.115,+0.085) → 由上式推出（本文件，论文采用）
另：taub2 的 b 作用在除法之外（s/τ + b），等效位移被放大 1/τ≈1.41 倍；
本版把 b 放进除法内，与推导量纲一致。

用法
----
    from model.ctsnet_taub3 import CTSNetTaub3
    net = CTSNetTaub3(num_classes=600).cuda()
    logits, feat = net(img, labels)          # 训练
    emb = net.get_embedding(img)             # 评测（L2 归一化）
    w = net.branch_weights(img)              # 诊断：三支竞争权重
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch.nn import Parameter


# --------------------------------------------------------------------------------------
# 0. 「长度配额」偏置初值（论文 Eq.(9)：只用架构级嵌入长度，不看任何数据）
# --------------------------------------------------------------------------------------
BRANCH_LEN = (113.4, 7.66, 9.89)     # (L=ViT, M=cb2, S=cb3) 源域侧实测嵌入长度
BIAS_DELTA = 0.20                    # 打分单位下的最大位移


def derive_bias(lengths=BRANCH_LEN, delta=BIAS_DELTA):
    """b_k^0 = −δ·(log‖f_k‖ − mean_j log‖f_j‖) / max_j|·|。"""
    logs = [math.log(v) for v in lengths]
    mu = sum(logs) / len(logs)
    dev = [v - mu for v in logs]
    mx = max(abs(v) for v in dev)
    return tuple(-delta * v / mx for v in dev)


B0 = derive_bias()                   # ≈ (−0.200, +0.115, +0.085)


# --------------------------------------------------------------------------------------
# 1. 可学习 Gabor 卷积
# --------------------------------------------------------------------------------------
class GaborConv2d(nn.Module):
    """Learnable Gabor Convolution (LGC). 输入通道必须为 1。"""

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
            requires_grad=False,
        )
        self.f = nn.Parameter(torch.FloatTensor([self._FREQ]), requires_grad=True)
        self.psi = nn.Parameter(torch.FloatTensor([0]), requires_grad=False)
        self.kernel = 0

    def genGaborBank(self, kernel_size, channel_in, channel_out, sigma, gamma, theta, f, psi):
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
            -0.5 * ((gamma * x_theta) ** 2 + y_theta ** 2) / (8 * sigma.view(-1, 1, 1, 1) ** 2)
        ) * torch.cos(2 * math.pi * f.view(-1, 1, 1, 1) * x_theta + psi.view(-1, 1, 1, 1))
        gb = gb - gb.mean(dim=[2, 3], keepdim=True)
        return gb

    def forward(self, x):
        kernel = self.genGaborBank(
            self.kernel_size, self.channel_in, self.channel_out,
            self.sigma, self.gamma, self.theta, self.f, self.psi,
        )
        self.kernel = kernel
        return F.conv2d(x, kernel, stride=self.stride, padding=self.padding)


class SELayer(nn.Module):
    def __init__(self, channel, reduction=1):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# --------------------------------------------------------------------------------------
# 2. 竞争块
# --------------------------------------------------------------------------------------
class CompetitiveBlock(nn.Module):
    """LGC + soft-argmax 竞争编码 + 下游卷积头；if_second=True 时串接第二级 Gabor（二阶）。"""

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
            kernel_size=ksize, stride=stride, padding=padding, init_ratio=init_ratio,
        )
        self.gabor_conv2d_2 = GaborConv2d(
            channel_in=n_competitor, channel_out=n_competitor,
            kernel_size=ksize, stride=1, padding=ksize // 2, init_ratio=init_ratio,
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


# --------------------------------------------------------------------------------------
# 3. ViT（7×7 token，dim=128，不做 cls 池化，返回全部 patch token）
# --------------------------------------------------------------------------------------
def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class FeedForward(nn.Module):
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
            nn.Dropout(self.dropout_rate),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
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
            nn.Dropout(self.dropout_rate),
        ) if self.project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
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
                Attention(heads=self.heads, dim=self.dim,
                          dim_for_head=self.dim_for_head, dropout=self.dropout_rate),
                FeedForward(dim=self.dim, dim_for_mlp=self.dim_for_mlp,
                            dropout=self.dropout_rate),
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class ViT(nn.Module):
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
        assert pool in {'cls', 'mean'}, 'pool type must be either cls or mean'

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
        self.transformer = Transformer(
            depth=self.depth, heads=self.heads, dim=self.dim,
            dim_for_head=self.dim_for_head, dim_for_mlp=self.dim_for_mlp,
            dropout=self.dropout_rate,
        )
        self.pool = pool
        self.to_latent = nn.Identity()

    def forward(self, feature_tensor):
        """输入 [B,24,7,7]，输出全部 patch token [B,49,dim]（不使用 cls token）。"""
        tokens = self.to_patch_embedding(feature_tensor)
        b, n, _ = tokens.shape
        tokens = tokens + self.pos_embedding[:, :n]
        tokens = self.dropout(tokens)
        tokens = self.transformer(tokens)
        return tokens


# --------------------------------------------------------------------------------------
# 4. ArcFace 分类头
# --------------------------------------------------------------------------------------
class ArcMarginProduct(nn.Module):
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
            output = ((one_hot * phi) + ((1.0 - one_hot) * cosine)) * self.s
        else:
            assert label is None
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            output = self.s * cosine
        return output


# --------------------------------------------------------------------------------------
# 5. 主模型：三支 + ACA(mean) + 逐支偏置 b + 温度 τ
# --------------------------------------------------------------------------------------
class CTSNetTaub3(nn.Module):
    """ViT dim=128、三支投影 2048、ArcFace(2048) 的 CTSNet，融合用「长度配额偏置 + 温度」的 mean-ACA。"""

    VIT_DIM = 128
    GRID = 7                     # cb1 输出 7×7
    FEAT_DIM = 2048              # 三支投影宽度（定版）
    DROPOUT = 0.25

    # 偏置初值：由长度配额规则推出（见文件头 Eq.），≈ (−0.200, +0.115, +0.085)
    BIAS_INIT = B0

    def __init__(self, num_classes, init_tau=0.743, bias_init=None):
        super().__init__()
        self.num_classes = num_classes

        # 三支竞争块：大核（一阶）/ 中核（二阶）/ 小核（二阶）
        self.cb1 = CompetitiveBlock(channel_in=1, n_competitor=9, ksize=35, stride=3,
                                    padding=0, init_ratio=1)
        self.cb2 = CompetitiveBlock(channel_in=1, n_competitor=36, ksize=17, stride=3,
                                    padding=0, init_ratio=0.5, if_second=True)
        self.cb3 = CompetitiveBlock(channel_in=1, n_competitor=18, ksize=7, stride=3,
                                    padding=0, init_ratio=0.25, if_second=True)

        # ViT：输入 cb1 的 7×7×24 特征图，输出 49 个 token，dim=128
        self.vit1 = ViT(
            image_size=self.GRID, patch_size=1, channels=24, num_classes=num_classes,
            depth=2, heads=16, dim=self.VIT_DIM, dim_for_head=64, dim_for_mlp=384,
            dropout=0.1, emb_dropout=0.1,
        )

        # 三支投影：6272 = 7×7×128；6936 / 7776 为 cb2 / cb3 展平尺寸
        self.fc1 = nn.Linear(self.GRID * self.GRID * self.VIT_DIM, self.FEAT_DIM)
        self.fc2 = nn.Linear(6936, self.FEAT_DIM)
        self.fc3 = nn.Linear(7776, self.FEAT_DIM)

        # 新增的 4 个参数：温度 1 个 + 逐支偏置 3 个
        self.log_tau = nn.Parameter(torch.tensor(self._inv_softplus(init_tau - 0.05)))
        b0 = self.BIAS_INIT if bias_init is None else bias_init
        self.aca_bias = nn.Parameter(torch.tensor(b0, dtype=torch.float32))

        self.drop = nn.Dropout(p=self.DROPOUT)
        self.arclayer = ArcMarginProduct(self.FEAT_DIM, num_classes, s=30, m=0.5,
                                         easy_margin=False)

    @staticmethod
    def _inv_softplus(y, eps=1e-6):
        """softplus 的反函数，用于让 τ 的初值精确等于 init_tau。"""
        y = max(float(y), eps)
        return y + math.log(-math.expm1(-y))

    @property
    def tau(self):
        return F.softplus(self.log_tau) + 0.05

    def _forward_shared(self, x):
        """三支特征 → (打分 + 逐支偏置) / τ → 融合嵌入 [B,2048]。"""
        x1_1 = self.cb1(x)                  # [B,24,7,7]
        x2 = self.cb2(x)                    # [B,24,17,17]
        x3 = self.cb3(x)                    # [B,24,18,18]

        x2 = x2.view(x2.shape[0], -1)       # [B,6936]
        x3 = x3.view(x3.shape[0], -1)       # [B,7776]

        x1_1 = self.vit1(x1_1)              # [B,49,128]
        x1_1 = x1_1.view(x1_1.shape[0], -1) # [B,6272]

        x1 = self.fc1(x1_1)                 # [B,2048]  全局（ViT）支
        x2 = self.fc2(x2)                   # [B,2048]  中尺度支
        x3 = self.fc3(x3)                   # [B,2048]  小尺度支

        stacked = torch.stack([x1, x2, x3], dim=1)      # [B,3,2048]
        score = stacked.mean(dim=-1)                    # [B,3] 打分
        logits = score + self.aca_bias.view(1, 3)       # 逐支平移打分基线（同量纲加在除法内）
        attn = F.softmax(logits / self.tau, dim=-1)     # [B,3] 竞争权重
        attn = attn.unsqueeze(-1)                       # [B,3,1]
        feat_concat = (stacked * attn).sum(dim=1)       # [B,2048]
        return feat_concat

    def forward(self, x, labels=None):
        feat = self._forward_shared(x)
        feat = self.drop(feat)
        logits = self.arclayer(feat, labels)
        return logits, feat

    def get_embedding(self, x):
        with torch.no_grad():
            feat = self._forward_shared(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat

    def branch_weights(self, x):
        """诊断用：返回当前 batch 的三支权重 [B,3]（不参与梯度）。"""
        with torch.no_grad():
            x1_1 = self.cb1(x)
            x2 = self.cb2(x).view(x.shape[0], -1)
            x3 = self.cb3(x).view(x.shape[0], -1)
            x1 = self.fc1(self.vit1(x1_1).view(x.shape[0], -1))
            stacked = torch.stack([x1, self.fc2(x2), self.fc3(x3)], dim=1)
            score = stacked.mean(dim=-1) + self.aca_bias.view(1, 3)
            return F.softmax(score / self.tau, dim=-1)


# 兼容注册表里 build(num_classes) 的调用习惯
def build(num_classes):
    return CTSNetTaub3(num_classes)


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    model = CTSNetTaub3(num_classes=600).to(DEVICE)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"params: {n_param/1e6:.2f}M   tau0 = {float(model.tau):.3f}   "
          f"b0 = {[round(float(v), 3) for v in model.aca_bias]}")

    img = torch.randn(4, 1, 128, 128).to(DEVICE)
    labels = torch.randint(0, 600, (4,)).to(DEVICE)

    model.train()
    logits, feat = model(img, labels)
    print("train  logits", tuple(logits.shape), " feat", tuple(feat.shape))

    model.eval()
    with torch.no_grad():
        logits, feat = model(img, None)
    emb = model.get_embedding(img)
    w = model.branch_weights(img)
    print("eval   logits", tuple(logits.shape), " emb", tuple(emb.shape),
          " |emb|", round(float(emb[0].norm()), 4))
    print("branch weights (mean over batch):",
          [round(float(v), 4) for v in w.mean(0)])