# -*- coding: utf-8 -*-
"""逐分支 Grad-CAM（图 4）：定版 CTSNetTaub3 / Tongji 测试集。

对每个样本，分别对大、中、小三个分支在「送入各自投影层之前的那张特征图」上
做 Grad-CAM，目标为该样本的预测类别 logit：

    大分支  -> vit1 输出的 7x7 token 网格（128 维/格）
    中分支  -> cb2 输出的 17x17 竞争图（24 通道）
    小分支  -> cb3 输出的 18x18 竞争图（24 通道）

融合是 a_k 加权求和、投影是线性的，所以同一目标 logit 对各分支特征图的梯度
已经包含了 a_k 的作用：三张 CAM 就是「融合输出把注意力放在哪里」的分支分解。

输出：02_paper/visualcomputer_r2/figures/gradcam_branches.pdf / .png
     以及 figures/gradcam_branches.txt（每个样本的预测、置信度、a_k）
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C                       # noqa: E402
import compat                            # noqa: E402
import model as MR                       # noqa: E402
compat.prepare()
from evaluate import make_loader         # noqa: E402

import matplotlib                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

SCHEME = "ctsnet_vit128_w2048_taub3"
CK = (ROOT / "model" / "ablation" / SCHEME / "weights" / "Tongji_weights"
      / f"{SCHEME}_t1_s0" / "ckpts" / "best.pth")
OUT = ROOT.parent / "02_paper" / "visualcomputer_r2" / "figures"
NAMES = ["Large (L)", "Medium (M)", "Small (S)"]
NSAMPLE = 3


def n_classes(ds):
    with open(C.split_dir(ds) / "label_map.csv", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def to_map(t, grid):
    """vit1 输出 [B,49,128] -> [B,128,7,7]；其余分支原样 [B,C,H,W]。"""
    if grid is None:
        return t
    return t.view(t.shape[0], grid, grid, -1).permute(0, 3, 1, 2)


def cam_from(act, grad):
    """Grad-CAM：权重 = 梯度在空间上的均值；cam = relu(sum_c w_c A_c)。"""
    w = grad.mean(dim=(2, 3), keepdim=True)                    # [1,C,1,1]
    cam = F.relu((w * act).sum(dim=1))[0]                      # [H,W]
    cam = cam - cam.min()
    m = cam.max()
    if m > 1e-12:
        cam = cam / m
    cam = F.interpolate(cam[None, None], size=(128, 128), mode="bilinear",
                        align_corners=False)[0, 0]
    return cam.detach().cpu().numpy()


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.linewidth": 0.6,
    })

    net = MR.get_model(SCHEME, n_classes("Tongji"))
    st = torch.load(CK, map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"] if "model" in st else st, strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(dev).eval()
    print("ckpt:", CK.name, "| device:", dev)

    split = C.split_dir("Tongji")
    loader = make_loader(split / "test.txt", (128, 128), None, None, 64)
    paths = loader.dataset.img_paths
    labels = np.array([int(v) for v in loader.dataset.labels])

    # ---------- 1) 选样本：预测正确、置信度最高，且三个不同身份 ----------
    logits_all = []
    with torch.no_grad():
        for x, _ in loader:
            logits_all.append(net(x.to(dev))[0].cpu())
    logits_all = torch.cat(logits_all).numpy()
    pred = logits_all.argmax(1)
    ok = pred == labels
    part = np.sort(logits_all, 1)
    margin = part[:, -1] - part[:, -2]

    picked, seen = [], set()
    for i in np.argsort(-margin):
        if not ok[i] or labels[i] in seen:
            continue
        picked.append(int(i)); seen.add(int(labels[i]))
        if len(picked) == NSAMPLE:
            break
    print("picked idx:", picked, "labels:", [int(labels[i]) for i in picked])

    # ---------- 2) 逐样本 Grad-CAM ----------
    GRID = 7                                     # vit1 输出 49 = 7x7 token
    specs = [("vit1", GRID), ("cb2", None), ("cb3", None)]
    acts, fcout = {}, {}
    handles = []

    def hook(key, grid):
        def h(mod, inp, out):
            out.retain_grad()
            acts[key] = (out, grid)
        return h

    def fchook(i):
        def h(mod, inp, out):
            fcout[i] = out.detach()
        return h

    for key, grid in specs:
        handles.append(getattr(net, key).register_forward_hook(hook(key, grid)))
    for i, nm in enumerate(["fc1", "fc2", "fc3"]):
        handles.append(getattr(net, nm).register_forward_hook(fchook(i)))

    rows, info = [], []
    for idx in picked:
        x, _ = loader.dataset[idx]
        x = x[None].to(dev)
        acts.clear(); fcout.clear()
        net.zero_grad(set_to_none=True)
        logits, _ = net(x)
        logits[0, int(pred[idx])].backward()

        cams, shapes = [], []
        for k, (key, grid) in enumerate(specs):
            t, _g = acts[key]
            a, gr = to_map(t.detach(), _g), to_map(t.grad, _g)
            assert gr is not None, key
            shapes.append(tuple(a.shape[1:]))
            cams.append(cam_from(a, gr))
            print(f"  sample {idx} {key:5s} act {tuple(a.shape[1:])} "
                  f"|grad|={float(gr.abs().mean()):.3e}")

        stack = torch.stack([fcout[0], fcout[1], fcout[2]], dim=1)   # [1,3,2048]
        score = stack.mean(dim=-1) + net.aca_bias.view(1, 3).detach()
        tau = F.softplus(net.log_tau) + 0.05
        w = F.softmax(score / tau, dim=-1)[0].detach().cpu().numpy()
        rows.append((idx, cams, w))
        info.append((int(idx), int(labels[idx]), int(pred[idx]),
                     float(torch.softmax(torch.tensor(logits_all[idx]), 0).max()),
                     [float(v) for v in w]))
    for h in handles:
        h.remove()
    print("branch map shapes:", shapes)

    # ---------- 3) 出图 ----------
    fig, axes = plt.subplots(NSAMPLE, 4, figsize=(7.2, 3.05))
    for r, (idx, cams, w) in enumerate(rows):
        img = cv2.imread(paths[idx], 0)
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
        base = img.astype(np.float32) / 255.0
        rgb = np.dstack([base] * 3)

        ax = axes[r, 0]
        ax.imshow(rgb)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"input (id {int(labels[idx])})", fontsize=7.5, pad=2)
        ax.set_ylabel(f"sample {r + 1}", fontsize=7.5)

        for c in range(3):
            ax = axes[r, c + 1]
            ax.imshow(rgb)
            ax.imshow(cams[c], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{NAMES[c]}   $a$={w[c]:.3f}", fontsize=7.0, pad=2)

    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.01,
                        wspace=0.05, hspace=0.16)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "gradcam_branches.pdf", bbox_inches="tight")
    fig.savefig(OUT / "gradcam_branches.png", dpi=400, bbox_inches="tight")
    print("saved", OUT / "gradcam_branches.pdf")

    with open(OUT / "gradcam_branches.txt", "w", encoding="utf-8") as f:
        f.write("scheme=%s  split=%s  n=%d  maps=%s\n"
                % (SCHEME, split / "test.txt", len(info), shapes))
        for idx, y, p, conf, w in info:
            f.write(f"idx={idx} label={y} pred={p} conf={conf:.4f} "
                    f"a=({w[0]:.4f},{w[1]:.4f},{w[2]:.4f})\n")
    print("weights mean:", np.mean([i[4] for i in info], axis=0).round(4))


if __name__ == "__main__":
    main()