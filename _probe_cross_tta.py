# -*- coding: utf-8 -*-
"""跨库探针：模型在 train_ds 训练，直接在 test_ds 测试集上算 Rank-1 / EER，可开关水平翻转 TTA。"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C          # noqa: E402
import compat               # noqa: E402
import model as MR          # noqa: E402
compat.prepare()
from evaluate import make_loader, rank1_from_embeddings, pair_scores, eer_tar_auc  # noqa: E402


def num_classes_of(ds):
    with open(C.split_dir(ds) / "label_map.csv", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def embed(net, loader, dev, tta):
    embs, labs = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(dev)
            e = net.get_embedding(imgs)
            if tta:
                e = torch.nn.functional.normalize(
                    e + net.get_embedding(torch.flip(imgs, dims=[3])), p=2, dim=1)
            embs.append(e.cpu())
            labs.append(labels)
    return torch.cat(embs), torch.cat(labs)


ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="ctsnet_vit128_w2048")
ap.add_argument("--train-ds", required=True)
ap.add_argument("--test-ds", required=True)
ap.add_argument("--ckpt", default=None, help="默认读该方案 seed 0 的 best.pth")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
net = MR.get_model(a.exp, num_classes_of(a.train_ds))
if net is None:
    net = compat.load_original_train().build_model(a.exp, num_classes_of(a.train_ds))
net = net.to(dev)
st = torch.load(a.ckpt or C.ckpt_path(a.exp, a.train_ds, 0), map_location=dev, weights_only=False)
net.load_state_dict(st["model"] if "model" in st else st, strict=True)
net.eval()

loader = make_loader(C.split_dir(a.test_ds) / "test.txt", C.TRAIN_ARGS["img_size"], None, None)
for tta in (False, True):
    e, y = embed(net, loader, dev, tta)
    g, i = pair_scores(e, y)
    m = eer_tar_auc(g, i)
    print(f"{a.exp:24s} {a.train_ds}->{a.test_ds:7s} tta={int(tta)}  "
          f"rank1={rank1_from_embeddings(e, y) * 100:.2f}  eer={m['eer'] * 100:.2f}")