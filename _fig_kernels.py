# -*- coding: utf-8 -*-
"""§2.4 图：一阶 Gabor 核与二阶（级联）核的形态对比。

一阶核： g(x,y) = -exp(-((gamma*x_t)^2 + y_t^2)/(8 sigma^2)) * cos(2 pi f x_t + psi)
二阶核： K = k1 (*) dil_s(k2)，支撑 k + s(k-1)（命题 1）

输出 figures/gabor_kernels.pdf / .png，并打印两个核的峰值频率与支撑尺寸。
参数取文中小分支学到的频率（f1=0.115, f2=0.260, s=3），其余形状量取一组便于观察的示意值。
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "savefig.dpi": 400,
})

OUT = os.environ.get("CTSNET_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
os.makedirs(OUT, exist_ok=True)


def gabor(k, sigma, gamma, f, theta, psi):
    r = (k - 1) / 2.0
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    xt = x * np.cos(theta) + y * np.sin(theta)
    yt = -x * np.sin(theta) + y * np.cos(theta)
    return -np.exp(-((gamma * xt) ** 2 + yt ** 2) / (8 * sigma ** 2)) * np.cos(
        2 * np.pi * f * xt + psi)


def dilate(k2, s):
    k = k2.shape[0]
    out = np.zeros(((k - 1) * s + 1, (k - 1) * s + 1))
    out[::s, ::s] = k2
    return out


def composite(k1, k2, s):
    """K = k1 (*) dil_s(k2)，用 scipy.signal.convolve2d 的 'full' 同尺寸。"""
    from scipy.signal import convolve2d
    return convolve2d(k1, dilate(k2, s), mode="full")


def spectrum(kern, n=256):
    pad = np.zeros((n, n))
    h, w = kern.shape
    r, c = (n - h) // 2, (n - w) // 2
    pad[r:r + h, c:c + w] = kern
    # 汉宁锥化，抑制零填充引入的旁瓣（只影响显示，不改变通带位置）
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    pad[r:r + h, c:c + w] = kern * win
    F = np.abs(np.fft.fftshift(np.fft.fft2(pad)))
    F /= F.max()
    fx = np.fft.fftshift(np.fft.fftfreq(n))
    return F, fx


# ---- 参数：小分支学到的频率，其余为示意形状量 ----
SIG1, GAMMA1, F1, TH1, PSI1 = 2.2, 0.70, 0.115, np.pi / 4, 0.0
SIG2, GAMMA2, F2, TH2, PSI2 = 1.5, 0.70, 0.260, np.pi / 4, 0.0
S = 3
K1 = 7
K2 = 7

k1 = gabor(K1, SIG1, GAMMA1, F1, TH1, PSI1)
k2 = gabor(K2, SIG2, GAMMA2, F2, TH2, PSI2)
K = composite(k1, k2, S)

S1, fx = spectrum(k1)
S2, _ = spectrum(K)

# 峰值径向频率
yy, xx = np.meshgrid(fx, fx, indexing="ij")
rad = np.sqrt(xx ** 2 + yy ** 2)
mask = rad > 0.02
peak1 = float(np.sum(S1 * rad * mask) / np.sum(S1 * mask))
peak2 = float(np.sum(S2 * rad * mask) / np.sum(S2 * mask))

print(f"k1 support {k1.shape[0]}x{k1.shape[1]}  peak radial freq {peak1:.3f}")
print(f"K  support {K.shape[0]}x{K.shape[1]}  peak radial freq {peak2:.3f}")

fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), gridspec_kw={"wspace": 0.28})

ax[0].imshow(k1, cmap="RdBu_r", vmin=-np.abs(k1).max(), vmax=np.abs(k1).max())
ax[0].set_title(r"(a) first stage $k_1$ (7$\times$7)", fontsize=7.5)
for i in range(K1 + 1):
    ax[0].axhline(i - 0.5, color="k", lw=0.25, alpha=0.5)
    ax[0].axvline(i - 0.5, color="k", lw=0.25, alpha=0.5)

ax[1].imshow(S1, cmap="magma", extent=[fx[0], fx[-1], fx[0], fx[-1]], origin="lower")
ax[1].set_title(r"(b) $|\hat{g}_1|$", fontsize=7.5)
ax[1].set_xlabel("$f_x$", fontsize=7)

ax[2].imshow(K, cmap="RdBu_r", vmin=-np.abs(K).max(), vmax=np.abs(K).max())
ax[2].set_title(r"(c) cascade $K$ (25$\times$25)", fontsize=7.5)

ax[3].imshow(S2, cmap="magma", extent=[fx[0], fx[-1], fx[0], fx[-1]], origin="lower")
ax[3].set_title(r"(d) $|\hat{K}|$", fontsize=7.5)
ax[3].set_xlabel("$f_x$", fontsize=7)

for a in ax:
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.5)

ax[1].set_xticks([]); ax[1].set_yticks([])
ax[3].set_xticks([]); ax[3].set_yticks([])

fig.savefig(os.path.join(OUT, "gabor_kernels.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "gabor_kernels.png"), bbox_inches="tight", pad_inches=0.02)
print("wrote gabor_kernels.pdf/.png")