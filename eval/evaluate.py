# -*- coding: utf-8 -*-
"""
评测引擎：加载 best.pth → 提取 L2 归一化特征 → 闭集 Rank-1 + 开集验证 EER/GI/ROC。
可叠加单一受控扰动（鲁棒性实验），可导出 ACA 分支权重（可解释性可视化）。

用法：
    python eval_engine.py --dataset Tongji --exp A1_orig --seed 0 --split test
    python eval_engine.py --dataset Tongji --exp A1_orig --split test --perturb blur --level 9
    python eval_engine.py --dataset Tongji --exp A1_orig --split test --dump-weights
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 01_code 根目录

import config as C
import compat
import model as model_registry
from perturb import Perturb

compat.prepare()
from PalmprintDataset import PalmprintDataset     # 原数据加载器，未改动


# ------------------------------------------------------------------ 指标
def rank1_from_embeddings(emb: torch.Tensor, labels: torch.Tensor) -> float:
    sim = emb @ emb.t()
    sim.fill_diagonal_(-2.0)
    pred = labels[sim.argmax(dim=1)]
    return (pred == labels).float().mean().item()


def pair_scores(emb: torch.Tensor, labels: torch.Tensor, max_pairs=4_000_000):
    """返回 (genuine, impostor) 余弦相似度数组。"""
    n = emb.shape[0]
    sim = (emb @ emb.t()).cpu().numpy()
    lab = labels.cpu().numpy()
    iu = np.triu_indices(n, k=1)
    if len(iu[0]) > max_pairs:                     # 超大测试集随机抽样，控制内存
        rng = np.random.default_rng(0)
        pick = rng.choice(len(iu[0]), max_pairs, replace=False)
        rows, cols = iu[0][pick], iu[1][pick]
    else:
        rows, cols = iu
    s = sim[rows, cols]
    same = lab[rows] == lab[cols]
    return s[same], s[~same]


def eer_tar_auc(genuine, impostor, far_targets=(1e-2, 1e-3)):
    if len(genuine) == 0 or len(impostor) == 0:
        return {"eer": None, "auc": None, "tar": {}}
    gen, imp = np.sort(genuine), np.sort(impostor)
    allv = np.concatenate([gen, imp])
    thr = np.unique(np.quantile(allv, np.linspace(0, 1, 2001)))
    far = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)
    tar = 1.0 - np.searchsorted(gen, thr, side="left") / len(gen)
    frr = 1.0 - tar
    idx = int(np.argmin(np.abs(far - frr)))
    eer = float((far[idx] + frr[idx]) / 2.0)
    order = np.argsort(far)
    auc = float(np.trapezoid(tar[order], far[order]))
    tar_at = {}
    for t in far_targets:
        j = int(np.searchsorted(far[order], t))
        tar_at[f"{t:g}"] = float(tar[order][min(j, len(tar) - 1)])
    return {"eer": eer, "auc": auc, "tar": tar_at,
            "eer_threshold": float(thr[idx])}


# ------------------------------------------------------------------ 数据
def build_transform(img_size, kind=None, level=None):
    ops = [transforms.Resize(img_size)]
    if kind not in (None, "none"):
        ops.append(Perturb(kind, level))
    ops += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(ops)


def make_loader(txt_path, img_size, kind, level, batch_size=64):
    ds = PalmprintDataset(txt=str(txt_path), transform=build_transform(img_size, kind, level),
                          target_size=tuple(img_size))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def extract(model, loader, device):
    embs, logits_all, labels_all, weights = [], [], [], []
    use_emb = hasattr(model, "get_embedding")
    dump_w = hasattr(model, "branch_weights")
    for imgs, labels in loader:
        imgs = imgs.to(device)
        if use_emb:
            embs.append(model.get_embedding(imgs).cpu())
        logits, feat = model(imgs)
        logits_all.append(logits.cpu())
        labels_all.append(labels)
        if dump_w and getattr(model, "fusion_name", "") not in ("equal", "fixed"):
            bw = model.branch_weights(imgs)
            if bw is not None:                 # 基线模型可能返回 None
                weights.append(bw.cpu())
    out = {
        "labels": torch.cat(labels_all),
        "logits": torch.cat(logits_all),
        "emb": torch.cat(embs) if embs else None,
        "weights": torch.cat(weights) if weights else None,
    }
    return out


# ------------------------------------------------------------------ 绘图
def plot_gi_roc(genuine, impostor, metrics, out_png, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    bins = np.linspace(min(genuine.min(), impostor.min()), 1.0, 60)
    ax.hist(impostor, bins=bins, alpha=0.55, label="Impostor", color="#888888", density=True)
    ax.hist(genuine, bins=bins, alpha=0.55, label="Genuine", color="#2c7fb8", density=True)
    if metrics.get("eer_threshold") is not None:
        ax.axvline(metrics["eer_threshold"], color="crimson", ls="--",
                   label=f"EER thr={metrics['eer_threshold']:.3f}")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title("Genuine / Impostor distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    gen, imp = np.sort(genuine), np.sort(impostor)
    thr = np.unique(np.quantile(np.concatenate([gen, imp]), np.linspace(0, 1, 2001)))
    far = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)
    tar = 1.0 - np.searchsorted(gen, thr, side="left") / len(gen)
    order = np.argsort(far)
    ax.plot(far[order], tar[order], color="#2c7fb8")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FAR")
    ax.set_ylabel("TAR")
    ax.set_title(f"ROC (AUC={metrics.get('auc', float('nan')):.4f})"
                 if metrics.get("auc") is not None else "ROC")
    ax.grid(alpha=0.25)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser("评测")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--exp", required=True, help="实验名，如 A1_orig / F4_mlp / compnet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", default=None, help="默认取 results/<ds>/<exp>_s<seed>/ckpts/best.pth")
    ap.add_argument("--perturb", default="none",
                    help="none / bright / blur / noise / down")
    ap.add_argument("--level", type=float, default=None)
    ap.add_argument("--dump-weights", action="store_true", help="导出分支融合权重")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ds = args.dataset
    split_txt = C.split_dir(ds) / f"{args.split}.txt"
    if not split_txt.exists():
        raise FileNotFoundError(f"缺少划分文件 {split_txt}，先跑 dataset/prepare_splits.py")
    num_classes = sum(1 for _ in open(C.split_dir(ds) / "label_map.csv", encoding="utf-8")) - 1

    ckpt = Path(args.ckpt) if args.ckpt else C.ckpt_path(args.exp, ds, args.seed)
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到权重 {ckpt}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    net = model_registry.get_model(args.exp, num_classes)
    if net is None:      # 基线（compnet/ccnet/...）走原 train.py 的工厂
        net = compat.load_original_train().build_model(args.exp, num_classes)
    model = net.to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model.eval()

    tag = args.split if args.perturb in (None, "none") else \
        f"{args.split}_{args.perturb}_{C.level_tag(args.level)}"
    loader = make_loader(split_txt, C.TRAIN_ARGS["img_size"], args.perturb, args.level)
    out = extract(model, loader, device)
    labels = out["labels"]

    result = {
        "dataset": ds, "exp": args.exp, "seed": args.seed, "split": tag,
        "num_images": int(labels.numel()),
        "num_classes": num_classes,
        "perturb": args.perturb, "level": args.level,
    }

    if out["emb"] is not None and args.split != "val":
        result["rank1"] = rank1_from_embeddings(out["emb"], labels)
        genuine, impostor = pair_scores(out["emb"], labels)
        m = eer_tar_auc(genuine, impostor)
        result.update({"eer": m.get("eer"), "auc": m.get("auc"),
                       "tar@far": m.get("tar", {}), "eer_threshold": m.get("eer_threshold"),
                       "n_genuine_pairs": int(len(genuine)),
                       "n_impostor_pairs": int(len(impostor))})
        if len(genuine) == 0:
            result["note"] = "验证集每类仅 1 张，无法组 genuine 对，只报 Rank-1"
        if not args.no_plot and len(genuine) and len(impostor):
            png = C.run_dir(args.exp, ds, args.seed) / f"eval_{tag}_gi_roc.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            plot_gi_roc(genuine, impostor, m, png,
                        f"{ds} | {args.exp} | {tag}")
            result["plot"] = str(png)
    else:
        # 基线（CompNet/CCNet/SF2Net/ResNet18）只有分类头，用 argmax 当 Rank-1
        pred = out["logits"].argmax(dim=1)
        result["rank1"] = float((pred == labels).float().mean().item())
        result["note"] = "该模型无 get_embedding 接口，未计算 EER"

    if args.dump_weights and out["weights"] is not None:
        root = C.run_dir(args.exp, ds, args.seed)
        root.mkdir(parents=True, exist_ok=True)
        csv_path = root / f"branch_weights_{tag}.csv"
        w = out["weights"].numpy()
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["label"] + [f"w{i}" for i in range(w.shape[1])])
            for lab, row in zip(labels.tolist(), w):
                wr.writerow([lab] + [f"{v:.6f}" for v in row])
        result["branch_weight_mean"] = [float(x) for x in w.mean(0)]
        result["branch_weight_std"] = [float(x) for x in w.std(0)]
        result["branch_weight_csv"] = str(csv_path)

    root = C.run_dir(args.exp, ds, args.seed)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / f"eval_{tag}.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    printable = {k: (round(v, 6) if isinstance(v, float) else v)
                 for k, v in result.items() if k in ("rank1", "eer", "auc", "tar@far", "split")}
    print(json.dumps(printable, ensure_ascii=False))
    print(f"[saved] {json_path}")


if __name__ == "__main__":
    main()
