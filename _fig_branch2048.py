# -*- coding: utf-8 -*-
"""三个分支映射到 2048 维后、加权之后 / 通道竞争之前的分布（图 3）。

读定版 taub3 的 Tongji 权重，在 Tongji 测试集上前向，取 fc1/fc2/fc3 的输出
（各 2048 维），乘上各自的融合权重 a_k，得到加权后、求和前的三个向量。

左图：三个 2048 维向量的取值分布（KDE，逐维取值池化）
右图：逐维均值随维度序号的变化（直流电平结构）

输出：figures/branch_2048_dist.pdf / .png
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C                      # noqa: E402
import compat                           # noqa: E402
import model as MR                      # noqa: E402
compat.prepare()
from evaluate import make_loader        # noqa: E402

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402

SCHEME = "ctsnet_vit128_w2048_taub3"
CK = ROOT / "model" / "ablation" / SCHEME / "weights" / "Tongji_weights" / f"{SCHEME}_t1_s0" / "ckpts" / "best.pth"
OUT = ROOT.parent / "02_paper" / "visualcomputer_r2" / "figures"
NAMES = ["L (large / ViT)", "M (medium)", "S (small)"]
COLORS = ["#1f4e79", "#c0504d", "#4f8a3d"]


def n_classes(ds):
    with open(C.split_dir(ds) / "label_map.csv", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "xtick.direction": "in", "ytick.direction": "in",
    })

    net = MR.get_model(SCHEME, n_classes("Tongji"))
    st = torch.load(CK, map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"] if "model" in st else st, strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(dev).eval()

    store = {}
    handles = []
    for i, nm in enumerate(["fc1", "fc2", "fc3"]):
        def mk(i):
            def h(mod, inp, out):
                store[i] = out.detach()
            return h
        handles.append(getattr(net, nm).register_forward_hook(mk(i)))

    B = {i: [] for i in range(3)}
    R = {i: [] for i in range(3)}
    W = []
    ld = make_loader(C.split_dir("Tongji") / "test.txt", (128, 128), None, None, batch_size=64)
    with torch.no_grad():
        for x, _ in ld:
            net.get_embedding(x.to(dev))
            stack = torch.stack([store[0], store[1], store[2]], dim=1)
            s = stack.mean(dim=-1)
            tau = F.softplus(net.log_tau) + 0.05
            a = F.softmax((s + net.aca_bias.view(1, -1)) / tau, dim=-1)
            W.append(a.cpu())
            for i in range(3):
                B[i].append((a[:, i:i + 1] * stack[:, i]).cpu())
                R[i].append(stack[:, i].cpu())
    for h in handles:
        h.remove()

    feats = {i: torch.cat(B[i]).numpy() for i in range(3)}          # [N,2048] 加权后
    raw = {i: torch.cat(R[i]).numpy() for i in range(3)}            # [N,2048] 加权前
    w = torch.cat(W)
    print("learned tau =", float(F.softplus(net.log_tau) + 0.05))
    print("mean weights =", [round(float(v), 4) for v in w.mean(0)])
    for i in range(3):
        f = feats[i]
        print(f"{NAMES[i]:20s} mean {f.mean():+.5f}  sd {f.std():.5f} "
              f"dim-mean sd {f.mean(0).std():.5f}  max|.| {np.abs(f).max():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    rng = np.random.default_rng(0)

    def smooth_curve(v, lo, hi, bins=240, sigma=3.0):
        v = np.clip(v, lo, hi)
        h, edges = np.histogram(v, bins=bins, range=(lo, hi), density=True)
        c = 0.5 * (edges[1:] + edges[:-1])
        k = np.exp(-0.5 * (np.arange(-8, 9) / sigma) ** 2)
        k /= k.sum()
        return c, np.convolve(h, k, mode="same")

    ax = axes[0]
    for i in range(3):
        xs, ys = smooth_curve(raw[i].reshape(-1), -12, 12)
        ax.plot(xs, ys, lw=1.1, color=COLORS[i],
                label=f"{NAMES[i]}  $\\sigma$={raw[i].std():.2f}")
    ax.set_xlabel("coordinate before weighting")
    ax.set_ylabel("density")
    ax.set_xlim(-12, 12)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 3)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("(a) the three 2048-d branches, raw", fontsize=8.5)

    ax = axes[1]
    for i in range(3):
        xs, ys = smooth_curve(feats[i].reshape(-1), -0.6, 0.6, bins=200, sigma=3.0)
        ax.plot(xs, ys, lw=1.1, color=COLORS[i],
                label=f"{NAMES[i]}  $\\sigma$={feats[i].std():.3f}")
    ax.set_xlabel("coordinate after weighting $a_k f_k$")
    ax.set_ylabel("density")
    ax.set_xlim(-0.6, 0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("(b) after weighting, before competition", fontsize=8.5)

    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "branch_2048_dist.pdf", bbox_inches="tight")
    fig.savefig(OUT / "branch_2048_dist.png", dpi=300, bbox_inches="tight")
    print("saved", OUT / "branch_2048_dist.pdf")


if __name__ == "__main__":
    main()