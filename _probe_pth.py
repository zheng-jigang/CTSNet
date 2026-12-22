# -*- coding: utf-8 -*-
"""只读探针：给一个 .pth，在指定库的 test 划分上算 Rank-1 / EER，不写任何结果文件。"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C          # noqa: E402
import model as MR          # noqa: E402
from evaluate import extract, make_loader, rank1_from_embeddings, pair_scores, eer_tar_auc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="ctsnet_vit128_w2048")
ap.add_argument("--dataset", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

ds = args.dataset
n_cls = sum(1 for _ in open(C.split_dir(ds) / "label_map.csv", encoding="utf-8")) - 1
dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
net = MR.get_model(args.exp, n_cls).to(dev)
state = torch.load(args.ckpt, map_location=dev, weights_only=False)
net.load_state_dict(state["model"] if "model" in state else state, strict=True)
net.eval()

loader = make_loader(C.split_dir(ds) / "test.txt", C.TRAIN_ARGS["img_size"], "none", None)
out = extract(net, loader, dev)
labels = out["labels"]
r1 = rank1_from_embeddings(out["emb"], labels)
g, i = pair_scores(out["emb"], labels)
m = eer_tar_auc(g, i)
print(f"{ds:7s} {Path(args.ckpt).name:14s} rank1={r1 * 100:.2f}  eer={m['eer'] * 100:.2f}  "
      f"auc={m['auc']:.4f}")