# -*- coding: utf-8 -*-
"""Shared building blocks used by every CTSNet ablation scheme.

Design rules
------------
1. One source of truth: ``GaborConv2d`` / ``CompetitiveBlock`` / ``ViT`` are
   loaded from ``model/backbone.py`` (the original CTSNet file, vendored
   unchanged). Point ``CTSNET_BACKBONE`` elsewhere if you keep your own copy.
2. Configuration only: kernel size (35/17/7), Gabor order (first/second) and
   the aggregation rule are parameters; nothing is hard-coded per scheme.
3. Shapes are probed from real tensors instead of being written down, except
   the ViT input, which is always resized to 7x7 (see below).

Why the ViT input is fixed at 7x7
---------------------------------
The original CTSNet has fc1 = 7*7*512 -> 1024. Feeding the 17x17 branch (289
tokens) straight into the ViT would make that layer 289*512 -> 1024, adding
~150M parameters and confounding the order-allocation ablation with the size
of the classifier. Branches whose spatial size is not 7 are therefore
adaptive-average-pooled first.
"""
import importlib.util
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# The competitive block and the Transformer encoder of the original CTSNet live
# in ``model/backbone.py`` (vendored unchanged, only rearranged into this
# package). Override the location with ``CTSNET_BACKBONE`` if you keep an
# external copy.
CTS_PATH = Path(os.environ.get("CTSNET_BACKBONE", Path(__file__).with_name("backbone.py")))


def load_backbone_module():
    """Load the original backbone file and register it as ``CTSNet``."""
    if "CTSNet" in sys.modules:
        return sys.modules["CTSNet"]
    spec = importlib.util.spec_from_file_location("CTSNet", str(CTS_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["CTSNet"] = mod
    spec.loader.exec_module(mod)
    return mod


cts = load_backbone_module()
CompetitiveBlock = cts.CompetitiveBlock
ViT = cts.ViT

# ArcFace 头统一由 heads.py 提供（s=30, m=0.5, easy_margin=False），
# 不再逐模型各写一份；in_features 才随架构变化
try:
    from .heads import ArcMarginProduct, make_arcface   # 作为 model.base 导入
except ImportError:                                     # 作为顶层 base 导入
    from heads import ArcMarginProduct, make_arcface

# 三个尺度：大核强响应 / 中核 / 小核细节
SCALES = {
    "L": {"ksize": 35, "n_competitor": 9,  "init_ratio": 1.00},
    "M": {"ksize": 17, "n_competitor": 36, "init_ratio": 0.50},
    "S": {"ksize": 7,  "n_competitor": 18, "init_ratio": 0.25},
}

FEAT_DIM = 1024      # 每支投影维度（参数量对齐时会被自动改写）
VIT_DIM = 512        # 原生 CTSNet 的 ViT 嵌入维度（v128 系列显式传 128 覆盖它）
DROPOUT = 0.25
VIT_TOKENS = 7

# 参数对齐基准：原生 CTSNet（L1M2S2 + ViT + ACA，600 类）实数 46.50M
PARAM_TARGET = 46_500_000
D_STEP = 32          # 投影宽度取 32 的整数倍
D_RANGE = (512, 3072)  # 搜索范围，防止数值退化


# ------------------------------------------------------------------ 融合机制
class BaseFusion(nn.Module):
    """输入 [B,K,1024] 的分支特征栈，输出 [B,1024]，并记录权重供可视化。"""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.register_buffer("_w", torch.full((1, k), 1.0 / k), persistent=False)

    def _mix(self, stack, w):
        self._w = w.detach()
        return (stack * w.unsqueeze(-1)).sum(dim=1)

    @staticmethod
    def _zscore(s, eps=1e-5):
        """样本内 z-score：扣掉三支的固有基线差，只留"本样本内谁更突出"。"""
        return (s - s.mean(dim=-1, keepdim=True)) / (s.std(dim=-1, keepdim=True) + eps)

    def forward(self, stack):
        raise NotImplementedError


class EqualFusion(BaseFusion):
    """等权平均（无参数，最朴素对照）。"""

    def forward(self, stack):
        k = stack.shape[1]
        return self._mix(stack, stack.new_full((stack.shape[0], k), 1.0 / k))


class FixedFusion(BaseFusion):
    """固定权重，手工调参、不随样本变化。"""

    WEIGHTS = (0.40, 0.35, 0.25)

    def __init__(self, k):
        super().__init__(k)
        w = torch.tensor(self.WEIGHTS[:k], dtype=torch.float32)
        self.register_buffer("fixed_w", (w / w.sum()).view(1, k))

    def forward(self, stack):
        return self._mix(stack, self.fixed_w.expand(stack.shape[0], -1))


class ChanAttnFusion(BaseFusion):
    """通道注意力：K 个分支当 K 个通道，SE 式 sigmoid 门控。"""

    def __init__(self, k):
        super().__init__(k)
        hidden = max(2, k // 2 + 1)
        self.fc1 = nn.Linear(k, hidden)
        self.fc2 = nn.Linear(hidden, k)

    def forward(self, stack):
        desc = stack.mean(dim=-1)
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(desc))))
        return self._mix(stack, g / (g.sum(dim=1, keepdim=True) + 1e-6))


class MLPFusion(BaseFusion):
    """MLP 预测器：用 [均值; 最大值] 描述子回归样本级权重。"""

    needs_dim = True          # 必须由主干传入实际投影维度 d，否则默认 FEAT_DIM=1024 会错位

    def __init__(self, k, dim=FEAT_DIM, hidden=128):
        super().__init__(k)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, k))

    def forward(self, stack):
        desc = torch.cat([stack.mean(dim=1), stack.amax(dim=1)], dim=1)
        return self._mix(stack, torch.softmax(self.mlp(desc), dim=1))


class NormMagFusion(BaseFusion):
    """按分支特征 L2 幅值归一化加权（无参数）。"""

    def forward(self, stack):
        n = stack.norm(dim=-1) + 1e-6
        return self._mix(stack, n / n.sum(dim=1, keepdim=True))


class ACAFusion(BaseFusion):
    """本文 ACA：分支特征均值当打分，softmax 得尺度竞争权重。"""

    def forward(self, stack):
        return self._mix(stack, torch.softmax(stack.mean(dim=-1), dim=-1))


class PAAcaFusion(BaseFusion):
    """先验锚定的分组竞争融合（PA-ACA）。

    要解决的问题
    ------------
    原版 ACA 的 score = mean_d(f_k) 比的是 1024 维特征的**直流电平**：
    L 支 fc1 = Linear(25088,1024)，fan-in 是 M/S 的 3.6 倍，特征均值天然是
    -3.44 而 M/S 是 +0.056，softmax 之后 L 永久停在 w≈0.015（实测逐样本 std
    只有 0.0013，五种扰动下 0.0147~0.0152，等于一个常量开关）。
    而单独评测 L 支在 Tongji 五个条件下 EER 都最低（3.51 / 12.34 / 5.33 /
    16.84 / 4.01%），即门控把最好、最抗扰的分支压掉了。

    本融合改两处
    ------------
    1) 打分改成「与可学习方向的余弦」，除以 ‖f‖ 消掉尺度与偏移 ——
       DC 电平再也不能决定胜负；∂w/∂f 从第一步起就非零，不会自锁。
    2) 把 D 维切成 groups 组，每组独立竞争后再平均 ——
       某一组的证据可以整体倒向 M/S（"中小尺度的敏感点"），
       但整支权重是各组均值，仍被尺度先验 b 拉住，不会整支翻盘。

        s_{k,g} = cos(u_g, f_k^(g))
        pi_{k,g} = softmax_k( s_{k,g} / tau + b_k )
        w_k      = mean_g pi_{k,g}
        fused    = sum_k w_k * f_k

    b 初始化为 log prior（默认 L=0.55，M=S=0.225）：训练起点就是"大尺度主导"，
    之后只有数据给出证据时才偏离；tau 可学习，控制"先验 vs 自适应"的折中。
    """

    needs_dim = True

    def __init__(self, k, dim=FEAT_DIM, groups=8, tau=1.0, prior=None):
        super().__init__(k)
        if dim % groups != 0:
            raise ValueError(f"dim={dim} 必须能被 groups={groups} 整除")
        self.groups = int(groups)
        self.gdim = dim // self.groups
        self.u = nn.Parameter(torch.randn(dim) * (1.0 / dim ** 0.5))
        # 名字带 log_tau：train.py 对该参数免 weight decay
        self.log_tau = nn.Parameter(torch.tensor(float(tau)).log())
        if prior is None:
            head = 0.55
            prior = [head] + [(1.0 - head) / max(1, k - 1)] * (k - 1)
        prior = torch.tensor(list(prior), dtype=torch.float32)
        self.bias = nn.Parameter(torch.log(prior))      # 尺度先验

    def tau(self):
        return self.log_tau.exp().clamp(0.05, 10.0)

    def forward(self, stack):
        B, K, D = stack.shape
        f = stack.view(B, K, self.groups, self.gdim)
        u = self.u.view(self.groups, self.gdim)
        num = (f * u).sum(dim=-1)                                  # [B,K,G]
        den = f.norm(dim=-1) * u.norm(dim=-1) + 1e-8               # [B,K,G]
        s = num / den                                              # 余弦 in [-1,1]
        logits = s / self.tau() + self.bias.view(1, K, 1)
        w = torch.softmax(logits, dim=1).mean(dim=-1)              # [B,K]
        return self._mix(stack, w)


class PADegFusion(BaseFusion):
    """退化感知的先验锚定融合（PA-Deg）。

    为什么不是 PAAcaFusion
    --------------------
    PAAcaFusion 只解决了"打分没有信息"（把直流电平换成余弦），但它看不见
    **这张图糊没糊**。实测（test/gate_observable.py）显示，以 L 为锚的余弦
    一致性在各退化条件之间的 Cohen's d 只有 0.30~1.49，和原来的 mean(f)
    （0.75~2.06）是同一量级 —— 它单独撑不起"退化感知"。

    真正分得开的是图像自身的 Laplacian 方差（test/scale_band_probe.py 同批
    数据实测）：clean 0.0028 / bright 0.022 / blur 0.00045 / down 0.00015 /
    noise40 1.92，条件间几乎不重叠。所以本融合用两路信号：

      gn      = clamp(log10 Var(∇²x) − LAP_REF, −3, 3)   逐样本、免标签
      s_{k,g} = cos(u_g, f_k^(g))                        组内竞争，保留"敏感点"
      logits  = s / tau + b_k + gamma_k · gn
      w_k     = mean_g softmax_k(logits)

    符号由频带实测反推，不是猜的（记 L≈16-32px、M≈8-16px、S≈4-8px）：
      noise40  → L 最好(10.99)  → gn 大 → gamma_L>0 抬 L
      bright   → L 略好(17.79)  → gn 中 → 同上，幅度小
      clean    → M 最好(10.31)  → gn≈0 → 回到中性先验
      blur/down→ M 最好(10.68/10.49) → gn 小 → gamma_M<0 ... 抬 M/S

    先验 b 取 clean 三带 EER 的倒数归一化：(0.34, 0.37, 0.29)，
    即 L 0.34 / M 0.37 / S 0.29 —— 比 PAAcaFusion 的 0.55 更接近实证。
    """

    needs_dim = True
    needs_input = True

    LAP_REF = -2.55          # log10(0.0028)，clean 条件下 Laplacian 方差的对数

    def __init__(self, k, dim=FEAT_DIM, groups=8, tau=1.0, prior=None):
        super().__init__(k)
        if dim % groups != 0:
            raise ValueError(f"dim={dim} 必须能被 groups={groups} 整除")
        self.groups = int(groups)
        self.gdim = dim // self.groups
        self.u = nn.Parameter(torch.randn(dim) * (1.0 / dim ** 0.5))
        self.log_tau = nn.Parameter(torch.tensor(float(tau)).log())
        if prior is None:
            prior = [0.34, 0.37, 0.29][:k] if k == 3 else [1.0 / k] * k
        prior = torch.tensor(list(prior), dtype=torch.float32)
        self.bias = nn.Parameter(torch.log(prior))
        # 符号固定、只学幅度：gn 上升 → 抬 L；gn 下降 → 抬 M/S
        g0 = [0.8, -0.4, -0.4] if k == 3 else [0.8] + [-0.4 / (k - 1)] * (k - 1)
        self.gamma = nn.Parameter(torch.tensor(g0[:k], dtype=torch.float32))
        self.register_buffer("_lap", torch.tensor(
            [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3))

    def tau(self):
        return self.log_tau.exp().clamp(0.05, 10.0)

    def degradation(self, x):
        """逐样本退化标量 gn ∈ [-3, 3]，0 表示"和训练域一样干净"。"""
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        lap = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"),
                       self._lap.to(x.dtype))
        v = lap.var(dim=[1, 2, 3], unbiased=False)
        return (torch.log10(v + 1e-8) - self.LAP_REF).clamp(-3.0, 3.0)

    def forward(self, stack, x=None):
        B, K, D = stack.shape
        f = stack.view(B, K, self.groups, self.gdim)
        u = self.u.view(self.groups, self.gdim)
        num = (f * u).sum(dim=-1)                                  # [B,K,G]
        den = f.norm(dim=-1) * u.norm(dim=-1) + 1e-8               # [B,K,G]
        s = num / den                                              # 余弦 in [-1,1]
        logits = s / self.tau() + self.bias.view(1, K, 1)
        if x is not None:
            gn = self.degradation(x).view(B, 1, 1)
            logits = logits + self.gamma.view(1, K, 1) * gn
        w = torch.softmax(logits, dim=1).mean(dim=-1)               # [B,K]
        return self._mix(stack, w)


class PADegFusionV2(PADegFusion):
    """PA-Deg v2：只把 gamma 的符号改对。

    v1 的 gamma = [+0.8, −0.4, −0.4] 把 M 和 S 一起当"高频"，于是 gn 变负（模糊/
    低清）时 M、S 同时涨。但频带实测的排序是：

        noise40 → L(10.99) > M(13.54) > S(29.03)     gn 大
        clean   → M(10.31) > L(11.08) > S(13.31)     gn ≈ 0
        blur/down → M(10.68/10.49) > L(11.28/10.81) > S(14.05/12.20)

    也就是说 **M 在两个极端都是最好的锚，S 在两个极端都是最差的**，只有 L 随
    gn 单调。所以正确的 gamma 是 [+0.8, 0.0, −0.8]：

        gn 大 → 抬 L（噪声下 L 最判别）
        gn 小 → 压 S（模糊/低清下 S 最差），M 原地不动当锚
    """

    def __init__(self, k, dim=FEAT_DIM, groups=8, tau=1.0, prior=None):
        super().__init__(k, dim=dim, groups=groups, tau=tau, prior=prior)
        g0 = [0.8, 0.0, -0.8] if k == 3 else [0.8] + [0.0] + [-0.8 / (k - 2)] * (k - 2)
        self.gamma = nn.Parameter(torch.tensor(g0[:k], dtype=torch.float32))


class AnchConsFusion(BaseFusion):
    """锚一致性 ACA（Anchor-Consistent ACA）。

    原版 ACA 用 score = mean_d(f_k) 打分，比的是 1024 维特征的直流电平：
    L 支 fan-in 是 M/S 的 3.6 倍，投影后均值天然低 3.49，softmax 后永久停在
    w≈0.015 —— 权重被特征幅值绑架，而不是被"靠不靠谱"决定。

    本融合把打分换成**方向一致性**，幅值被 L2 归一化彻底除掉：

        f~_k  = f_k / (‖f_k‖ + eps)
        rho_M = f~_M · f~_L        （以稳健的大尺度支 L 为锚）
        rho_S = f~_S · f~_L

        s_L = b_L                  （L 自身保留自由偏置，不强行自比）
        s_M = beta · rho_M + b_M
        s_S = beta · rho_S + b_S
        w   = softmax(s)
        f   = Σ_k w_k f_k          （用原始未归一化特征混合）

    语义：M/S 与稳健纹理方向的贴合度决定其权重 —— 被噪声/模糊带偏时 rho 掉、
    权重自动让给 L；个别样本里 M/S 仍与全局纹理对齐时依旧拿得到高权重，
    保留样本自适应。b 是可学习先验，管干净场景的默认偏好。
    参数只有 4 个：bias(3) + log_beta(1)。
    """

    def __init__(self, k, beta=5.0, prior=None):
        super().__init__(k)
        if k != 3:
            raise ValueError("AnchConsFusion 目前只实现 K=3（L/M/S）")
        self.bias = nn.Parameter(torch.tensor([0.2, 0.0, 0.0]))
        self.log_beta = nn.Parameter(torch.tensor(float(beta)).log())

    def beta(self):
        return self.log_beta.exp().clamp(0.1, 50.0)

    def forward(self, stack):
        B, K, D = stack.shape
        fn = F.normalize(stack, p=2, dim=-1, eps=1e-8)
        rho = (fn * fn[:, 0:1]).sum(dim=-1)                        # [B,K]，L 自身=1
        s = torch.cat([self.bias[0:1].expand(B, 1),
                       self.beta() * rho[:, 1:2] + self.bias[1:2],
                       self.beta() * rho[:, 2:3] + self.bias[2:3]], dim=1)
        w = torch.softmax(s, dim=-1)                               # [B,K]
        return self._mix(stack, w)


class ACATempFusion(BaseFusion):
    """
    ACA + learnable temperature (used by the temperature-only variant)。

        w = softmax( mean_d(x_k) / τ ),  τ = exp(log_tau)

    τ 初始化为 1，此时与原 ACA 逐位等价（保证对比只差一个标量）；
    训练中 τ 变大 → 权重趋于均匀（三支都被用上，缓解大核被压制）；
    τ 变小 → 权重更尖锐（更接近单支）。log_tau 被限制在 [ln 0.02, ln 50] 内防数值爆炸。
    """

    def __init__(self, k, init_tau=1.0, tau_min=0.02, tau_max=50.0):
        super().__init__(k)
        self.log_tau = nn.Parameter(torch.tensor(float(math.log(init_tau))))
        self.tau_min, self.tau_max = float(tau_min), float(tau_max)

    def tau(self):
        lo, hi = math.log(self.tau_min), math.log(self.tau_max)
        return self.log_tau.clamp(lo, hi).exp()

    def forward(self, stack):
        return self._mix(stack, torch.softmax(stack.mean(dim=-1) / self.tau(), dim=-1))


class INNormFusion(BaseFusion):
    """
    分支独立归一（independent norm）：三支各自 L2 归一，再打分。

        f̃_k = f_k / (‖f_k‖₂ + ε),  s_k = mean(f̃_k),  w = softmax(s / τ)

    目的：抹掉 ViT(L) 与 CB(M/S) 主干输出的幅值差异，让打分只反映"方向一致性"，
    而不是"特征有多大"。τ 固定为 1，不引入可学习参数。
    """

    def __init__(self, k, tau=1.0, eps=1e-8):
        super().__init__(k)
        self.tau = float(tau)
        self.eps = float(eps)

    def forward(self, stack):
        n = stack.norm(dim=-1, keepdim=True) + self.eps        # [B,K,1]
        score = (stack / n).mean(dim=-1)                       # [B,K]
        return self._mix(stack, torch.softmax(score / self.tau, dim=-1))


class GrpNormFusion(BaseFusion):
    """
    分组归一：大尺度单独一组，中/小尺度共享一个归一化尺度。

        ‖f_L‖ 独立；‖f_M‖ 与 ‖f_S‖ 取平均作为 M/S 共同的归一化因子

    用来检验"M、S 是否本属同一分布"这个假设：如果 M/S 统计确实接近，
    共享尺度不会损失信息；否则会人为造成偏差。
    """

    def __init__(self, k, tau=1.0, eps=1e-8):
        super().__init__(k)
        assert k == 3, "grpnorm 假设 [L, M, S] 三支"
        self.tau = float(tau)
        self.eps = float(eps)

    def forward(self, stack):
        n = stack.norm(dim=-1) + self.eps                       # [B,K]
        scale = torch.stack([n[:, 0], (n[:, 1] + n[:, 2]) / 2.0,
                             (n[:, 1] + n[:, 2]) / 2.0], dim=1)  # [B,K]
        score = (stack / scale.unsqueeze(-1)).mean(dim=-1)
        return self._mix(stack, torch.softmax(score / self.tau, dim=-1))


class ScoreZFusion(BaseFusion):
    """
    只对"打分"做样本内标准化，特征本身不动。

        s_k = mean(f_k);  z_k = (s_k − mean_j s_j) / (std_j s_j + ε);  w = softmax(z / τ)

    本质是把三支打分的固有基线偏移（L 天然低）扣掉，只保留"本样本内谁更突出"。
    与 innorm/grpnorm 的区别：不改特征幅值，只改打分尺度。
    """

    def __init__(self, k, tau=1.0, eps=1e-5):
        super().__init__(k)
        self.tau = float(tau)
        self.eps = float(eps)

    def forward(self, stack):
        s = stack.mean(dim=-1)                                  # [B,K]
        z = (s - s.mean(dim=-1, keepdim=True)) / (s.std(dim=-1, keepdim=True) + self.eps)
        return self._mix(stack, torch.softmax(z / self.tau, dim=-1))


class L2ScoreFusion(BaseFusion):
    """
    打分 = 分支特征 L2 范数（"能量"型）。

        s_k = ‖f_k‖₂,  w = softmax(z(s) / τ)

    与 ACA 的 mean 打分相比：均值会被正负分量抵消，L2 只看整体幅值。
    z(s) 与 scoz 用同一套样本内尺度对齐，保证与其它策略只差"统计量"这一项；
    否则原始 ‖f‖ 量级差近 10 倍（L 支 fan-in 大），softmax 会直接退化成 one-hot。
    """

    def __init__(self, k, tau=1.0):
        super().__init__(k)
        self.tau = float(tau)

    def forward(self, stack):
        s = self._zscore(stack.norm(dim=-1))                     # [B,K]
        return self._mix(stack, torch.softmax(s / self.tau, dim=-1))


class StdScoreFusion(BaseFusion):
    """
    打分 = 分支特征标准差（"离散度/信息量"型）。

        s_k = std_d(f_k),  w = softmax(z(s) / τ)

    与幅值型相反：不看特征多大，看分支输出内部起伏多剧烈。
    """

    def __init__(self, k, tau=1.0):
        super().__init__(k)
        self.tau = float(tau)

    def forward(self, stack):
        s = self._zscore(stack.std(dim=-1, unbiased=False))      # [B,K]
        return self._mix(stack, torch.softmax(s / self.tau, dim=-1))


class LinearScoreFusion(BaseFusion):
    """
    可学习线性打分（"任务感知"型）。

        s_k = a_k·f_k + b_k,  w = softmax(z(s) / τ)

    a_k 初始化为 1/D、b_k 初始化为 0，此时 s_k ≡ mean_d(f_k)，起点与 scoz 逐位一致；
    训练中被识别损失驱动，自己去学"哪些方向该被重视"，相当于把固定的均值打分
    换成可学习打分（只多 3·(D+1) 个参数）。
    """

    needs_dim = True

    def __init__(self, k, dim=FEAT_DIM, tau=1.0):
        super().__init__(k)
        self.tau = float(tau)
        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(k)])
        with torch.no_grad():
            for lin in self.proj:
                lin.weight.fill_(1.0 / dim)
                lin.bias.zero_()

    def forward(self, stack):
        s = torch.cat([lin(stack[:, i]) for i, lin in enumerate(self.proj)], dim=1)  # [B,K]
        return self._mix(stack, torch.softmax(self._zscore(s) / self.tau, dim=-1))


class ProtoCosFusion(BaseFusion):
    """
    相似度/置信型打分：每支自带一个类别原型库，取"最像的那个类"的余弦相似度当打分。

        s_k = max_c cos(f_k, P_{k,c}),  w = softmax(g · z(s))

    含义是"这一支有多确信自己认得出来"，而不是"这一支数值有多大"，因此不继承
    ViT/Conv 的幅值偏置。原型库 P 可学习（k·C·D 个参数），g = exp(log_tau)
    为可学习增益（余弦值域只有 [-1,1]，不放大几乎退化成均权）。
    """

    needs_dim = True
    needs_classes = True

    def __init__(self, k, dim=FEAT_DIM, num_classes=600, gain=1.0,
                 gain_min=0.2, gain_max=20.0):
        super().__init__(k)
        self.proto = nn.Parameter(torch.randn(k, num_classes, dim) * 0.02)
        # 名字里带 log_tau：train.py 会对该参数免 weight decay（衰减会把它拉回 0）
        self.log_tau = nn.Parameter(torch.tensor(float(math.log(gain))))
        self.gain_min, self.gain_max = float(gain_min), float(gain_max)

    def gain(self):
        lo, hi = math.log(self.gain_min), math.log(self.gain_max)
        return self.log_tau.clamp(lo, hi).exp()

    def forward(self, stack):
        f = F.normalize(stack, dim=-1)                          # [B,K,D]
        p = F.normalize(self.proto, dim=-1)                     # [K,C,D]
        cos = torch.einsum("bkd,kcd->bkc", f, p)                # [B,K,C]
        s = cos.max(dim=-1).values                              # [B,K]
        return self._mix(stack, torch.softmax(self._zscore(s) * self.gain(), dim=-1))


class MixedStatFusion(BaseFusion):
    """混合统计量竞争融合（mixed-statistic ACA，注册名 "mixstat"）。

    想法（以尺度性质选统计量）
    ------------------------
    三支不该共用一种统计量，统计量要和尺度本身的性质对得上：

        L（大尺度，16–32 px 带通）  → t_L = mean_d(f_L)   全局纹理激活程度（DC 电平）
        M（中尺度）                 → t_M = mean_d(f_M)
        S（小尺度，4–8 px 细脊线）  → t_S = var_d(f_S)    特征内部起伏 = 细节能量

    统计量只是**中介**：它只决定"这一支该分多少权重"，不进入特征本身。

        t_k = STAT_k(f_k)                     [B,K] 中介标量
        z_k = (t_k − μ_k) / σ_k               逐线索标准化（1-D BN，见下）
        s_k = g_k · z_k + b_k                 逐支可学习增益/偏置
        w   = softmax(s)                      整支共享的权重
        out = Σ_k w_k · f̃_k                   权重乘回完整 1024 维特征

    三处必须偏离"字面方案"的地方（都是数学/优化上绕不开的）
    ---------------------------------------------------
    1) **方差不该在归一化后的向量上算。** 对 ‖f‖₂ = 1 的向量有恒等式
           var(f) = (1/D)‖f‖² − mean(f)² = 1/D − mean(f)²
       即方差是均值的确定性函数，完全冗余，a_S 学不到独立信息。
       所以统计量在**原始特征**上取（方差 = 真实的细节能量），归一化只用于
       加权求和的输入。开关 stat_on_norm=True 可复现字面版本的退化行为。

    2) **加权求和的输入先各自 L2 归一化。** 否则 out 的模长由幅值最大的那支
       （L 均值 −3.44 对 M/S 的 +0.056）决定，权重再准也会被幅值覆盖。

    3) **三条线索量纲差 3 个数量级**（随机初始化实测 mean: L 1.8e-2 /
       M −1.1e-3 / S var 3.2e-3，且 S 的跨样本 sd 只有 3e-5），直接拼进
       softmax 会一支独大。这里对每条线索做 1-D BatchNorm（running stats，
       momentum 0.1，eval 用冻结统计）—— 尺度由数据自己定，不依赖手工常数，
       也不受初始化偶然性影响。增益 g 在 log 空间学习：Adam 是尺度无关的，
       直接学 a 会让 g 小的支相对步长远大于 g 大的支。

    参数量：2K = 6（g、b 各三个），加 BN 的 2K 个 buffer。
    """

    def __init__(self, k, norm_mix=True, stat_on_norm=False, eps=1e-5, momentum=0.1):
        super().__init__(k)
        self.k_ = int(k)
        self.norm_mix = bool(norm_mix)
        self.stat_on_norm = bool(stat_on_norm)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.log_g = nn.Parameter(torch.zeros(k))      # 增益，初值 1
        self.b = nn.Parameter(torch.zeros(k))          # 偏置，初值 0
        self.register_buffer("cue_mean", torch.zeros(k))
        self.register_buffer("cue_var", torch.ones(k))

    def gain(self):
        return self.log_g.exp().clamp(1e-3, 1e3)

    def _stats(self, f):
        """[B,K,D] → [B,K]：前 K−1 支用均值，最后一支（S）用方差。"""
        mean = f.mean(dim=-1)
        var = f.var(dim=-1, unbiased=False)
        t = mean.clone()
        t[:, -1] = var[:, -1]
        return t

    def _standardize(self, t):
        if self.training:
            with torch.no_grad():
                m = t.mean(dim=0)
                v = t.var(dim=0, unbiased=False)
                self.cue_mean.mul_(1 - self.momentum).add_(self.momentum * m)
                self.cue_var.mul_(1 - self.momentum).add_(self.momentum * v)
            return (t - m) / (v.sqrt() + self.eps)
        return (t - self.cue_mean) / (self.cue_var.sqrt() + self.eps)

    def forward(self, stack):
        B, K, D = stack.shape
        fn = F.normalize(stack, p=2, dim=-1, eps=1e-8)
        t = self._stats(fn if self.stat_on_norm else stack)
        z = self._standardize(t)
        s = (z * self.gain().view(1, K) + self.b.view(1, K)).clamp(-12.0, 12.0)
        w = torch.softmax(s, dim=-1)
        return self._mix(fn if self.norm_mix else stack, w)


class AlignVecAttFusion(BaseFusion):
    """向量内部注意力 + 幅值对齐的分支竞争融合（注册名 "vatt"）。

    流程（用户方案）
    --------------
    1) cb2 / cb3 先做**向量内部 softmax 注意力**，再用它调制自身特征：
           a_M = softmax(f_M / tau)，f_M' = a_M ⊙ f_M
           a_S = softmax(f_S / tau)，f_S' = a_S ⊙ f_S
       （沿 1024 维做注意力，强响应维度被放大 —— 即"向量内部注意力"）
    2) 取 cb2、cb3 调制后的平均幅值，把 ViT 支缩放到这个幅值：
           A_avg = (‖f_M'‖ + ‖f_S'‖)/2，  f_L' = f_L · A_avg / ‖f_L‖
    3) 三支各自出置信标量后跨分支 softmax：
           t_L = mean(f_L'/‖f_L'‖)，t_M = mean(f_M'/‖f_M'‖)，
           t_S = Σ_i a_S,i · (f_S'/‖f_S'‖)_i
           w = softmax([g_L·t_L, g_M·t_M, g_S·t_S])
    4) 融合：out = w_L f_L' + w_M f_M' + w_S f_S'

    关键取舍（实测逼出来的，不是随意改）
    -------------------------------
    **归一化只用来算置信，融合用的是原始（对齐后）特征。** 直接混合 L2 归一化
    后的三支会训不动：随机初始化下实测 M/S 归一化向量的两两余弦已达
    0.980 / 0.987（L 0.812），方向里几乎没有样本差异，判别信息主要存在幅值
    里；一旦归一化，混合结果近似"常量方向 + 微小扰动"，softmax 的 logit 全是
    同一个值，损失钉在 log(C)+s·m = 21.4 再也下不来（ctsnet_mixstat 就是这么
    死的：3 个 epoch 训练损失 20.86/20.58/20.69，验证准确率 0.0017）。

    参数量：3（g_L/g_M/g_S，无偏置）。
    """

    def __init__(self, k, tau=0.2, eps=1e-8):
        super().__init__(k)
        if k != 3:
            raise ValueError("AlignVecAttFusion 只实现 K=3（L/M/S）")
        self.tau = float(tau)
        self.eps = float(eps)
        self.log_g = nn.Parameter(torch.zeros(k))     # 置信增益，初值 1

    def gains(self):
        return self.log_g.exp().clamp(0.1, 100.0)

    def forward(self, stack):
        B, K, D = stack.shape
        fL, fM, fS = stack[:, 0], stack[:, 1], stack[:, 2]

        # 1) cb2 / cb3 内部 softmax 注意力 + 自调制
        att_M = torch.softmax(fM / self.tau, dim=-1)
        fM_att = att_M * fM
        att_S = torch.softmax(fS / self.tau, dim=-1)
        fS_att = att_S * fS

        # 2) ViT 幅值对齐到 cb2/cb3 的平均幅值
        A_avg = 0.5 * (fM_att.norm(dim=-1, keepdim=True) + fS_att.norm(dim=-1, keepdim=True))
        fL_al = fL * A_avg / (fL.norm(dim=-1, keepdim=True) + self.eps)

        # 3) 置信标量（归一化只服务于打分）
        tL = F.normalize(fL_al, p=2, dim=-1, eps=self.eps).mean(dim=-1)
        tM = F.normalize(fM_att, p=2, dim=-1, eps=self.eps).mean(dim=-1)
        tS = (att_S * F.normalize(fS_att, p=2, dim=-1, eps=self.eps)).sum(dim=-1)
        score = torch.stack([tL, tM, tS], dim=1) * self.gains().view(1, K)

        # 4) 跨分支 softmax → 权重 → 融合原始（对齐后）特征
        w = torch.softmax(score, dim=-1)
        mixed = torch.stack([fL_al, fM_att, fS_att], dim=1)
        return self._mix(mixed, w)


class HandCraftDegFusion(BaseFusion):
    """纯手工退化感知融合（注册名 "hcraft"，**零参数**）。

    设计动机
    --------
    ACA 的门控是学出来的，会记住训练集的固定配比（实测 w=(0.015,0.493,0.492)，
    逐样本 std 0.0013，等于常量开关）。这里把融合规则整个换成手工公式：
    输入只有一个物理量（图像清晰度），输出三支权重，**没有任何可学习参数**，
    因此不存在"记住训练分布"的问题；网络只能去适配这条固定规则。

    公式（k / t_L / t_S / c 全部手工标定，见下）
    ------------------------------------------
        q    = log10 Var(∇²x)                     逐样本，免标签
        w_L' = σ( k(q − t_L) )                    越清晰越信任大尺度（ViT 全局）
        w_S' = σ( k(q − t_S) )                    要很清晰才信任小尺度（细脊线）
        w_M' = σ(−k(q − t_L)) + c                 越模糊越靠中尺度兜底
        w    = w' / Σ w'

    常数来源（实测四库 test 的 q 分位数，见 test/degrad_curve_fit.py 口径）
        Tongji −2.593 / CASIA −2.780 / IITD −1.475 / PolyU −1.363
    取 t_L = Tongji 中位数 −2.60，使训练域正好落在映射的中点；
    t_S = −2.35 比 t_L 高 0.25，表达"小尺度要更清晰才敢用"的先验；
    k = 1.5 让过渡发生在约 1 个 log 单位内（跨库位移 1.2 个单位 → 权重明显移动）。

    实际权重（代入上式）
        Tongji(−2.59) → (0.29, 0.37, 0.34)  近均衡
        CASIA(−2.78) → (0.29, 0.48, 0.23)   偏糊 → 中尺度兜底
        IITD (−1.48) → (0.44, 0.16, 0.41)   清晰 → 大/小尺度主导
        PolyU(−1.36) → (0.44, 0.15, 0.41)   最清晰 → 同上
    """

    needs_input = True

    K_STEEP = 1.5      # 过渡陡度
    T_L = -2.60        # 大尺度的半开点（Tongji 中位数）
    T_S = -2.35        # 小尺度的半开点
    BASE_M = 0.15      # 中尺度的基线，保证任何条件下都不会被完全关掉

    def __init__(self, k):
        super().__init__(k)
        if k != 3:
            raise ValueError("HandCraftDegFusion 只实现 K=3（L/M/S）")
        self.register_buffer("_lap", torch.tensor(
            [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3))

    def clarity(self, x):
        """逐样本清晰度 q = log10 Var(∇²x)。"""
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        lap = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"),
                       self._lap.to(x.dtype))
        v = lap.var(dim=[1, 2, 3], unbiased=False)
        return torch.log10(v + 1e-8)

    def forward(self, stack, x=None):
        B = stack.shape[0]
        if x is None:                       # 兜底：拿不到输入就用训练域中位数
            q = torch.full((B,), self.T_L, device=stack.device, dtype=stack.dtype)
        else:
            q = self.clarity(x).to(stack.dtype)

        wL = torch.sigmoid(self.K_STEEP * (q - self.T_L))
        wS = torch.sigmoid(self.K_STEEP * (q - self.T_S))
        wM = torch.sigmoid(-self.K_STEEP * (q - self.T_L)) + self.BASE_M
        w = torch.stack([wL, wM, wS], dim=1)
        w = w / w.sum(dim=1, keepdim=True)
        return self._mix(stack, w)


class ACATempBiasFusion(BaseFusion):
    """本文定版规则：ACA + 可学习温度 + 逐支可学习偏置（Eq.(7) 同形）。

        w = softmax( (mean_d(f_k) + b_k) / τ ),   τ = softplus(log_tau) + 0.05

    参数量 1 + K。b 的初值由「长度配额」推出：三支嵌入长度 ‖f‖ 的差异
        g_k    = log‖f_k‖ − mean_j log‖f_j‖
        b_k^0  = − δ · g_k / max_j |g_j|,        δ = 0.20
    代入 (113.4, 7.66, 9.89) 得 b^0 = (−0.200, +0.115, +0.085)。
    δ 是唯一标量常数，只用架构级嵌入长度，不涉及任何目标域数据。
    """

    B0 = (-0.200, 0.115, 0.085)      # 长度配额初值
    DELTA = 0.20

    def __init__(self, k, tau_floor=0.05):
        super().__init__(k)
        self.log_tau = nn.Parameter(torch.zeros(1))                  # τ^0 ≈ 0.743
        self.bias = nn.Parameter(torch.tensor(self.B0[:k], dtype=torch.float32))
        self.tau_floor = float(tau_floor)

    def tau(self):
        return F.softplus(self.log_tau) + self.tau_floor

    def forward(self, stack):
        s = stack.mean(dim=-1)
        w = torch.softmax((s + self.bias.view(1, -1)) / self.tau(), dim=-1)
        return self._mix(stack, w)


class ZNormMainFusion(BaseFusion):
    """主分支 Z 归一化，然后照常打分融合（纪要新增消融 ①）。

        f_L ← (f_L − mean_d f_L) / (std_d f_L + ε)      # 逐样本、跨全部维度
        s_k  = mean_d(f_k),   w = softmax(s)

    目的：抹掉主分支的直流电平与幅值，看「打分再竞争」是否还成立。
    """

    def __init__(self, k, eps=1e-5):
        super().__init__(k)
        self.eps = float(eps)

    def forward(self, stack):
        f0 = stack[:, 0]
        m = f0.mean(dim=-1, keepdim=True)
        sd = f0.std(dim=-1, unbiased=False, keepdim=True)
        f0 = (f0 - m) / (sd + self.eps)
        f = torch.stack([f0] + [stack[:, i] for i in range(1, stack.shape[1])], dim=1)
        return self._mix(f, torch.softmax(f.mean(dim=-1), dim=-1))


class CatLinearFusion(BaseFusion):
    """三支拼接后用一个线性层映射到输出维度（纪要新增消融 ②）。

        z = W · [f_L ; f_M ; f_S] + b,   W ∈ R^{D × 3D}

    凸组合约束 Σa_k = 1 被去掉；没有可解释的分支权重（_w 记为均匀）。
    """

    needs_dim = True

    def __init__(self, k, dim=FEAT_DIM):
        super().__init__(k)
        self.proj = nn.Linear(k * int(dim), int(dim))
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out", nonlinearity="linear")
        nn.init.zeros_(self.proj.bias)

    def forward(self, stack):
        self._w = stack.new_full((stack.shape[0], stack.shape[1]), 1.0 / stack.shape[1])
        return self.proj(stack.reshape(stack.shape[0], -1))


FUSIONS = {
    "hcraft": HandCraftDegFusion,
    "vatt": AlignVecAttFusion,
    "mixstat": MixedStatFusion,
    "equal": EqualFusion,
    "fixed": FixedFusion,
    "chanattn": ChanAttnFusion,
    "mlp": MLPFusion,
    "normmag": NormMagFusion,
    "aca": ACAFusion,
    "paaca": PAAcaFusion,
    "padg": PADegFusion,
    "padg2": PADegFusionV2,
    "anch": AnchConsFusion,
    "aca_t": ACATempFusion,
    "aca_tb": ACATempBiasFusion,
    "znorml": ZNormMainFusion,
    "catlin": CatLinearFusion,
    "innorm": INNormFusion,
    "grpnorm": GrpNormFusion,
    "scoz": ScoreZFusion,
    "l2": L2ScoreFusion,
    "std": StdScoreFusion,
    "lin": LinearScoreFusion,
    "pcos": ProtoCosFusion,
}


# ------------------------------------------------------------------ 参数化主干
class DepthMatchedFirstOrderBlock(CompetitiveBlock):
    """深度匹配的一阶对照块（R2.2 用）。

    与二阶 CompetitiveBlock 逐项对齐：
      深度     —— 仍然是「两级卷积 + 竞争归一 + SE + PPU 下游头」，层数与张量形状不变
      通道     —— n_competitor 不变
      感受野   —— 第二级核尺寸、stride、padding 不变
    唯一改动：把第二级的学习型 Gabor 带通（genGaborBank 生成零均值振荡核）
    换成同尺寸的普通卷积 nn.Conv2d —— 单级线性滤波即一阶，不再级联带通。

    于是「二阶 vs 一阶」的差异只剩算子本身，深度/宽度/下游头全部被控制住，
    不会出现「二阶赢是因为多了一层卷积」的混淆。
    """

    def __init__(self, channel_in, n_competitor, ksize, stride, padding,
                 init_ratio=1, o1=32, o2=24, if_second=True):
        # 先用 if_second=True 建，拿到与二阶完全相同的 PPU 下游头
        super().__init__(channel_in=channel_in, n_competitor=n_competitor,
                         ksize=ksize, stride=stride, padding=padding,
                         init_ratio=init_ratio, o1=o1, o2=o2, if_second=True)
        # 丢掉第二级 Gabor（以及它那几个自适应参数），换成同尺寸普通卷积
        del self.gabor_conv2d_2
        self.plain_conv2 = nn.Conv2d(n_competitor, n_competitor, ksize,
                                     stride=1, padding=ksize // 2, bias=True)
        # Kaiming 初始化，量级与 Gabor 响应对齐
        nn.init.kaiming_normal_(self.plain_conv2.weight, mode="fan_out",
                                nonlinearity="relu")
        nn.init.zeros_(self.plain_conv2.bias)
        self.if_second = "plain"

    def forward(self, x):
        x = self.gabor_conv2d_1(x)
        x_1 = (self.weight_chan * self.argmax(x)
               + self.weight_spa * (self.argmax_x(x) + self.argmax_y(x)))
        x_1 = self.se1(x_1)

        x = self.plain_conv2(x)          # ← 一阶算子替代第二级 Gabor 带通
        x_2 = (self.weight_chan * self.argmax(x)
               + self.weight_spa * (self.argmax_x(x) + self.argmax_y(x)))
        x_2 = self.se2(x_2)

        x = self.conv1_2(x_2)
        x = self.maxpool(x)
        return self.conv2_2(x)


class CTSVariant(nn.Module):
    """
    branches: [(尺度字母, 阶数), ...]；第一个分支接 ViT。
    接口与原生 CTSNet 一致：forward(x, labels) -> (logits, feat)，
    get_embedding(x) -> L2 归一化特征。

    target_params
    -------------
    给定时做参数量对齐：投影宽度 D 由闭式解反推，使总参数贴近 target_params。

        总参数 = 固定部分(conv/SE/Gabor/ViT) + D·(Σin_i + n) + D·num_classes
        D = (target − 固定部分) / (Σin_i + n + num_classes)

    Σin_i 是各支展平后的输入维度，随「阶数」变化（二阶分支空间分辨率翻倍，
    in 会涨 3~4 倍），所以换阶数后 D 会自动缩小/放大来抵消，总参数保持同一量级。
    注意：不做 ViT 时第一个分支不池化到 7×7，直接展平原分辨率，避免一次砍掉 2000 万参数。
    """

    def __init__(self, num_classes, branches, fusion="aca", img_size=128,
                 use_vit=True, target_params=None, d_step=D_STEP, d_range=D_RANGE,
                 second="gabor", vit_dim=None, fixed_dim=None):
        super().__init__()
        self.num_classes = num_classes
        self.branch_specs = list(branches)
        self.fusion_name = fusion
        self.use_vit = use_vit
        self.img_size = img_size
        self.vit_dim = int(vit_dim or VIT_DIM)
        self.fixed_dim = fixed_dim
        # second = "gabor"：二阶支的第二级用 Gabor 带通（原实现）
        # second = "plain"：二阶支的第二级换成同尺寸普通卷积（深度匹配的一阶对照）
        self.second = second

        # 先按 FEAT_DIM 建一次，量出与投影宽度无关的固定参数
        self._build(self.fixed_dim or FEAT_DIM)
        self.embed_dim = self.fixed_dim or FEAT_DIM
        self.param_note = ""

        if target_params and self.fixed_dim is None:
            fixed = self._count() - self._proj_params(FEAT_DIM)
            slope = self._sum_in + len(self.branch_specs) + num_classes
            d_raw = (target_params - fixed) / float(slope)
            d = int(round(d_raw / d_step) * d_step)
            d = max(d_range[0], min(d_range[1], int(d)))
            if d != FEAT_DIM:
                self._build(d)
            self.embed_dim = self.fc_dim
            self.param_note = (f"target={target_params / 1e6:.2f}M "
                               f"actual={self._count() / 1e6:.2f}M "
                               f"dev={(self._count() - target_params) / target_params * 100:+.2f}%")

    # ------------------------------------------------------------ 构建
    def _build(self, d):
        """按投影宽度 d 重建全部子层（重复调用会替换旧子模块）。"""
        self.fc_dim = d
        blocks = []
        for scale, order in self.branch_specs:
            s = SCALES[scale]
            cls = (DepthMatchedFirstOrderBlock
                   if (order == 2 and self.second == "plain") else CompetitiveBlock)
            blocks.append(cls(
                channel_in=1, n_competitor=s["n_competitor"], ksize=s["ksize"],
                stride=3, padding=0, init_ratio=s["init_ratio"], if_second=(order == 2),
            ))
        self.blocks = nn.ModuleList(blocks)

        probes = []
        with torch.no_grad():
            for blk in self.blocks:
                blk.eval()
                probes.append(blk(torch.zeros(1, 1, self.img_size, self.img_size)).shape[1:])
        c0, h0, w0 = probes[0]

        if self.use_vit:
            self.vit_pool = (nn.AdaptiveAvgPool2d(VIT_TOKENS)
                             if (h0, w0) != (VIT_TOKENS, VIT_TOKENS) else nn.Identity())
            self.vit = ViT(image_size=VIT_TOKENS, patch_size=1, channels=c0,
                           num_classes=self.num_classes, depth=2, heads=16, dim=self.vit_dim,
                           dim_for_head=64, dim_for_mlp=384, dropout=0.1, emb_dropout=0.1)
            first_in = VIT_TOKENS * VIT_TOKENS * self.vit_dim
        else:
            self.vit_pool = nn.Identity()
            self.vit = None
            first_in = c0 * h0 * w0

        ins = [first_in] + [c * h * w for c, h, w in probes[1:]]
        self.fcs = nn.ModuleList([nn.Linear(i, d) for i in ins])
        self._sum_in = sum(ins)
        self._ins = ins

        fcls = FUSIONS[self.fusion_name]
        fkw = {}
        if getattr(fcls, "needs_dim", False):
            fkw["dim"] = int(d)
        if getattr(fcls, "needs_classes", False):
            fkw["num_classes"] = int(self.num_classes)
        self.fusion = fcls(len(self.branch_specs), **fkw)
        self.drop = nn.Dropout(p=DROPOUT)
        self.arclayer = make_arcface(d, self.num_classes)

    # ------------------------------------------------------------ 统计
    def _count(self):
        return sum(p.numel() for p in self.parameters())

    def _proj_params(self, d):
        """与 D 线性相关的那部分：各支投影 + 分类头"""
        return d * (self._sum_in + len(self.branch_specs)) + d * self.num_classes

    def describe(self):
        orders = "".join(f"{s}{o}" for s, o in self.branch_specs)
        return (f"{orders}  vit={'on' if self.use_vit else 'off'}  "
                f"in={self._ins}  D={self.embed_dim}  "
                f"params={self._count() / 1e6:.2f}M")

    def _forward_shared(self, x):
        feats = []
        for i, blk in enumerate(self.blocks):
            t = blk(x)
            if i == 0 and self.use_vit:
                t = self.vit(self.vit_pool(t))
            feats.append(self.fcs[i](t.reshape(t.shape[0], -1)))
        stack = torch.stack(feats, dim=1)
        if getattr(self.fusion, "needs_input", False):
            return self.fusion(stack, x=x)
        return self.fusion(stack)

    def forward(self, x, labels=None):
        feat = self.drop(self._forward_shared(x))
        return self.arclayer(feat, labels), feat

    def get_embedding(self, x):
        with torch.no_grad():
            return F.normalize(self._forward_shared(x), p=2, dim=1)

    def branch_weights(self, x):
        """融合权重 [B,K]，可视化用。"""
        self._forward_shared(x)
        return self.fusion._w


def build_variant(num_classes, branches, fusion="aca", use_vit=True, target_params=None):
    return CTSVariant(num_classes, branches, fusion=fusion, use_vit=use_vit,
                      target_params=target_params)


def build_matched(num_classes, orders, use_vit=True, fusion="aca",
                  target_params=PARAM_TARGET, second="gabor",
                  vit_dim=None, dim=None):
    """orders = {"L":1,"M":2,"S":2} —— 按尺度-阶次建参数量对齐到 target_params 的模型。

    second="plain" 时，所有二阶支的第二级换成同尺寸普通卷积，
    得到「深度匹配的一阶对照」（支路层数不变，只把级联带通压成单级）。

    vit_dim / dim：显式指定 ViT 嵌入维度与三支投影宽度。
        两者给定时不再做参数量反推（target_params 被忽略），
        用于把消融变体直接建在定版配置（ViT dim 128 + D=2048）上。
    """
    branches = [(s, int(orders[s])) for s in ("L", "M", "S") if s in orders]
    if vit_dim is not None or dim is not None:
        return CTSVariant(num_classes, branches, fusion=fusion, use_vit=use_vit,
                          target_params=None, second=second,
                          vit_dim=int(vit_dim or VIT_DIM), fixed_dim=int(dim or FEAT_DIM))
    return CTSVariant(num_classes, branches, fusion=fusion, use_vit=use_vit,
                      target_params=target_params, second=second)
