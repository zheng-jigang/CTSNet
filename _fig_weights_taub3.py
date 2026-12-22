# -*- coding: utf-8 -*-
"""定版（可学习温度 τ）分支权重图：逐样本权重 + τ=1 与学习值的对比。

产出：
    figures/weight_flow.png   逐样本权重（按 w_L 排序的堆叠面积 + 熵）
    figures/weight_shift.png  τ=1 vs τ* 的权重与幅值占比
    reports/weight_final_taub3.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import compat
import model as MR
compat.prepare()
from evaluate import make_loader

SCHEME = "ctsnet_vit128_w2048_taub3"
DS = "Tongji"
NAMES = ["L", "M", "S"]
COLORS = {"L": "#1f77b4", "M": "#d9791c", "S": "#2b8a3e"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 400,
})


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = (ROOT / "model" / "ablation" / SCHEME / "weights" / f"{DS}_weights"
          / f"{SCHEME}_t1_s0" / "ckpts" / "best.pth")
    n_cls = sum(1 for _ in open(C.split_dir(DS) / "label_map.csv", encoding="utf-8")) - 1
    net = MR.get_model(SCHEME, n_cls)
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"]
                        if "model" in torch.load(ck, map_location="cpu",
                                                 weights_only=False)
                        else torch.load(ck, map_location="cpu", weights_only=False),
                        strict=True)
    net.to(dev).eval()
    tau = float(F.softplus(net.log_tau) + 0.05)
    bias = net.aca_bias.detach() if hasattr(net, "aca_bias") else torch.zeros(3, device=dev)

    store, handles = {}, []
    for i, nm in enumerate(["fc1", "fc2", "fc3"]):
        def mk(i):
            def h(mod, inp, out):
                store.setdefault("b", {})[i] = out.detach()
            return h
        handles.append(getattr(net, nm).register_forward_hook(mk(i)))

    W, W1, NR = [], [], []
    ld = make_loader(C.split_dir(DS) / "test.txt", (128, 128), None, None, batch_size=32)
    with torch.no_grad():
        for x, _ in ld:
            x = x.to(dev)
            net.get_embedding(x)
            st = torch.stack([store["b"][i] for i in range(3)], 1)   # [B,3,D]
            sc = st.mean(-1)
            W.append(F.softmax((sc + bias) / tau, -1).cpu())
            W1.append(F.softmax(sc / 1.0, -1).cpu())
            NR.append(st.norm(dim=-1).cpu())
    for h in handles:
        h.remove()

    W, W1, NR = torch.cat(W), torch.cat(W1), torch.cat(NR)
    norm = NR.mean(0)
    print(f"tau* = {tau:.4f}  b = {[round(float(v),4) for v in bias]}  n = {len(W)}")
    for tag, Wm in (("learned", W), ("plain", W1)):
        w = Wm.mean(0)
        amp = w * norm
        print(f"  {tag}: w {w[0]:.4f}/{w[1]:.4f}/{w[2]:.4f}  "
              f"share {[round(float(v), 2) for v in amp / amp.sum() * 100]}  "
              f"std {Wm.std(0).mean():.5f}")

    with open(ROOT / "reports" / "weight_final_taub3.csv", "w", encoding="utf-8",
              newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["idx", "wL_tau", "wM_tau", "wS_tau", "wL_1", "wM_1", "wS_1"])
        for i in range(len(W)):
            wr.writerow([i] + [round(float(v), 5) for v in W[i]] +
                        [round(float(v), 5) for v in W1[i]])

    fig_dir = ROOT.parent / "02_paper" / "visualcomputer_r2" / "figures"

    # ---- panel (a): 逐样本权重堆叠（按 w_L 排序）----
    keep = W[:, 0].argsort(descending=True)
    Ws = W[keep].numpy()
    x = np.arange(len(Ws))
    ent = -(W.clamp_min(1e-12).log() * W).sum(1) / np.log(3)
    ent_s = ent[keep].numpy()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7),
                           gridspec_kw={"width_ratios": [2.2, 1.5], "wspace": 0.32})
    ax[0].stackplot(x, Ws[:, 0], Ws[:, 1], Ws[:, 2],
                    colors=[COLORS[n] for n in NAMES], alpha=0.90,
                    labels=[r"$a_\mathrm{L}$", r"$a_\mathrm{M}$", r"$a_\mathrm{S}$"])
    ax[0].set_xlim(0, len(Ws))
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("test samples (sorted by $a_\\mathrm{L}$)")
    ax[0].set_ylabel("branch weight")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3,
                 frameon=False, fontsize=7.5, handlelength=1.1, columnspacing=1.4,
                 handletextpad=0.5)
    ax[0].text(0.99, 0.96, f"$\\bar a$ = " + " / ".join(f"{v:.3f}" for v in W.mean(0).tolist()),
               transform=ax[0].transAxes, ha="right", va="top", fontsize=7.0,
               color="white")
    ax[1].hist(W[:, 0].numpy(), bins=40, color=COLORS["L"], alpha=0.85,
               edgecolor="black", linewidth=0.4)
    ax[1].axvline(float(W[:, 0].mean()), color="black", ls="--", lw=0.9)
    ax[1].set_xlabel(r"per-sample $a_\mathrm{L}$")
    ax[1].set_ylabel("count")
    ax[1].text(0.97, 0.94, f"$\\sigma$ = {W.std(0)[0]:.4f}",
               transform=ax[1].transAxes, ha="right", va="top", fontsize=7.5)
    for a in ax:
        a.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "weight_flow.png", bbox_inches="tight")
    plt.close(fig)

    # ---- panel (b')：τ=1 vs τ* 的权重与幅值占比 ----
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6),
                           gridspec_kw={"wspace": 0.34})
    xs = np.arange(3)
    width = 0.36
    w1, w2 = W1.mean(0).numpy(), W.mean(0).numpy()
    s1 = (W1.mean(0) * norm).numpy()
    s1 = s1 / s1.sum() * 100
    s2 = (W.mean(0) * norm).numpy()
    s2 = s2 / s2.sum() * 100
    for a, (v1, v2, lbl) in zip(ax, [(w1, w2, "weight"), (s1, s2, "amplitude share (%)")]):
        b1 = a.bar(xs - width / 2, v1, width, color="#b0b0b0", edgecolor="black",
                   linewidth=0.5, label=r"plain rule ($\tau=1$, $\boldsymbol{b}=\boldsymbol{0}$)")
        b2 = a.bar(xs + width / 2, v2, width, color=[COLORS[n] for n in NAMES],
                   edgecolor="black", linewidth=0.5, label=r"learned calibration")
        a.set_xticks(xs)
        a.set_xticklabels([r"large $f_\mathrm{L}$", r"medium $f_\mathrm{M}$",
                           r"small $f_\mathrm{S}$"], fontsize=7.5)
        a.set_ylabel(lbl if a is ax[0] else "amplitude share (%)", fontsize=8)
        a.bar_label(b1, fmt="%.2f", fontsize=6.5, padding=1)
        a.bar_label(b2, fmt="%.2f", fontsize=6.5, padding=1)
        a.margins(y=0.18)
        a.tick_params(labelsize=7.5)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[0].set_ylabel("weight", fontsize=8)
    
    fig.tight_layout()
    fig.savefig(fig_dir / "weight_shift.png", bbox_inches="tight")
    plt.close(fig)
    print("[写出]", fig_dir / "weight_flow.png", fig_dir / "weight_shift.png")


if __name__ == "__main__":
    main()



