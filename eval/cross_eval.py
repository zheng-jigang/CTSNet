# -*- coding: utf-8 -*-
"""Cross-dataset evaluation: train on one database, test on the others.

The source classifier is discarded and only the embedding is used, so no
target-domain image, label or template takes part in training or model
selection. Pass several targets to build a row (or a full matrix) of the
transfer table.

Examples
--------
    # one transfer cell, plus horizontal-flip test-time augmentation
    python eval/cross_eval.py --exp ctsnet_vit128_w2048_taub3 \
        --train-ds Tongji --test-ds CASIA --tta

    # every target for one source, written to CSV
    python eval/cross_eval.py --exp ctsnet_vit128_w2048_taub3 \
        --train-ds Tongji --test-ds CASIA IITD PolyU COEP REST \
        --csv reports/cross_taub3_Tongji.csv

    # all six sources against each other (the six-by-six matrix of Table 4)
    python eval/cross_eval.py --exp ctsnet_vit128_w2048_taub3 \
        --train-ds Tongji CASIA IITD PolyU COEP REST \
        --test-ds Tongji CASIA IITD PolyU COEP REST --csv reports/matrix_6x6.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import config as C                                        # noqa: E402
import model as model_registry                            # noqa: E402
from evaluate import eer_tar_auc, make_loader, pair_scores, rank1_from_embeddings  # noqa: E402


def num_classes_of(dataset):
    """Number of identities of a dataset, read from its label map."""
    path = C.split_dir(dataset) / "label_map.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run dataset/prepare_splits.py first")
    with open(path, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


@torch.no_grad()
def embed(net, loader, device, tta=False):
    """L2-normalised embeddings of every test image."""
    embs, labels = [], []
    for imgs, y in loader:
        imgs = imgs.to(device)
        e = net.get_embedding(imgs)
        if tta:
            e = F.normalize(e + net.get_embedding(torch.flip(imgs, dims=[3])), p=2, dim=1)
        embs.append(e.cpu())
        labels.append(y)
    return torch.cat(embs), torch.cat(labels)


def main(argv=None):
    ap = argparse.ArgumentParser("cross-dataset evaluation")
    ap.add_argument("--exp", required=True, help="scheme name, e.g. ctsnet_vit128_w2048_taub3")
    ap.add_argument("--train-ds", required=True, nargs="+", help="source database(s)")
    ap.add_argument("--test-ds", required=True, nargs="+", help="target database(s)")
    ap.add_argument("--ckpt", default=None,
                    help="explicit checkpoint; default is the seed-<seed> best.pth of the source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tta", action="store_true", help="average the embedding with its mirror image")
    ap.add_argument("--csv", default=None, help="write the cells to this CSV")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = []

    for source in args.train_ds:
        ckpt = args.ckpt
        if ckpt is None:
            path = C.run_dir(args.exp, source, args.seed) / "ckpts" / "best.pth"
            if not path.exists():
                print(f"[skip] {args.exp} has no checkpoint for {source}: {path}")
                continue
            ckpt = path

        net = model_registry.get_model(args.exp, num_classes_of(source))
        state = torch.load(ckpt, map_location=device, weights_only=False)
        net.load_state_dict(state["model"] if "model" in state else state, strict=True)
        net = net.to(device).eval()

        for target in args.test_ds:
            loader = make_loader(C.split_dir(target) / "test.txt", C.TRAIN_ARGS["img_size"],
                                 None, None)
            emb, labels = embed(net, loader, device, tta=args.tta)
            genuine, impostor = pair_scores(emb, labels)
            eer = eer_tar_auc(genuine, impostor)["eer"]
            rank1 = rank1_from_embeddings(emb, labels) * 100.0
            row = {"source": source, "target": target,
                   "rank1": round(rank1, 2), "eer": round(eer * 100.0, 2) if eer else None}
            rows.append(row)
            print(f"{args.exp:26s} {source:7s} -> {target:7s} tta={int(args.tta)}  "
                  f"rank1={row['rank1']:6.2f}  eer={row['eer']}")

    if args.csv and rows:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[csv] {len(rows)} cells written to {out}")


if __name__ == "__main__":
    main()