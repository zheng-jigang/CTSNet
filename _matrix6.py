# -*- coding: utf-8 -*-
"""6 源域 × 6 目标库矩阵 + 闭集指标（支持 --tag 的权重目录）。

    python _matrix6.py --exps ctsnet_vit128_w2048_taub2:ctsnet_vit128_w2048_taub2_t1 \
                       --out reports/cross_6x6_taub2.csv

- 每个源域单独加载自己的 best.pth（分类头类别数按源域），只比 embedding；
- 指标与 test/evaluate.py、test/cross_dataset.py 同源，数字可与既有表并排；
- 行格式与 reports/cross_dataset.csv 一致，方便合并建表。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C                      # noqa: E402
import compat                           # noqa: E402
import model as MR                      # noqa: E402
compat.prepare()
from evaluate import (make_loader, extract, rank1_from_embeddings,  # noqa: E402
                      pair_scores, eer_tar_auc)

FIELDS = ["exp", "train_dataset", "test_dataset", "num_classes_train", "num_classes_test",
          "images", "rank1", "eer", "auc", "tar@far1e-3", "eer_threshold", "seconds", "note"]
DATASETS = ["Tongji", "CASIA", "IITD", "PolyU", "COEP", "REST"]


def num_classes_of(ds):
    p = C.split_dir(ds) / "label_map.csv"
    return sum(1 for _ in open(p, encoding="utf-8")) - 1


def net_of(exp, nc, device):
    net = MR.get_model(exp, nc)
    if net is None:
        net = compat.load_original_train().build_model(exp, nc)
    return net.to(device)


def run_one(exp, run_name, src, tgt, device, bs=64):
    ck = ROOT / "model" / "ablation" / exp / "weights" / f"{src}_weights" / run_name / "ckpts" / "best.pth"
    if not ck.exists():
        ck = C.scheme_dir(exp) / "weights" / f"{src}_weights" / run_name / "ckpts" / "best.pth"
    if not ck.exists():
        return None
    nc_src, nc_tgt = num_classes_of(src), num_classes_of(tgt)
    net = net_of(exp, nc_src, device)
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd,
                        strict=True)
    net = net.to(device).eval()
    ld = make_loader(C.split_dir(tgt) / "test.txt", C.TRAIN_ARGS["img_size"], None, None,
                     batch_size=bs)
    t0 = time.time()
    out = extract(net, ld, device)
    lb = out["labels"]
    row = {"exp": exp, "train_dataset": src, "test_dataset": tgt,
           "num_classes_train": nc_src, "num_classes_test": nc_tgt,
           "images": int(lb.numel()), "note": ""}
    row["rank1"] = rank1_from_embeddings(out["emb"], lb)
    g, i = pair_scores(out["emb"], lb)
    m = eer_tar_auc(g, i)
    row["eer"] = m.get("eer")
    row["auc"] = m.get("auc")
    row["tar@far1e-3"] = (m.get("tar") or {}).get("0.001")
    row["eer_threshold"] = m.get("eer_threshold")
    row["seconds"] = round(time.time() - t0, 1)
    del net
    torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True,
                    help="每条写成 exp:run_name（run_name 是权重目录名，含 tag）")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--self", action="store_true", help="同时算闭集（train=test 的对角格）")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for spec in a.exps:
        exp, run_name = spec.split(":")
        print(f"\n===== {exp}  (run={run_name}) =====")
        for src in a.datasets:
            if not (C.split_dir(src) / "test.txt").exists():
                continue
            line = []
            for tgt in a.datasets:
                if tgt == src and not a.self:
                    continue
                r = run_one(exp, run_name, src, tgt, device, a.batch_size)
                if r is None:
                    line.append(f"{tgt}:--")
                    continue
                rows.append(r)
                line.append(f"{tgt} {r['rank1']*100:.2f}/{r['eer']*100:.2f}")
                print(f"  {src:>6}→{tgt:<6} R1 {r['rank1']*100:6.2f}  EER {r['eer']*100:5.2f}",
                      flush=True)
            if not line:
                print(f"  [skip] {src} 无权重")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"\n[写出] {out}  ({len(rows)} cells)")

    # 均值汇总（便于快速判断）
    for exp in {r["exp"] for r in rows}:
        sel = [r for r in rows if r["exp"] == exp]
        if not sel:
            continue
        m1 = sum(r["rank1"] for r in sel) / len(sel) * 100
        m2 = sum(r["eer"] for r in sel) / len(sel) * 100
        print(f"[avg ] {exp:34s} cells={len(sel):3d}  mean R1 {m1:6.2f}  mean EER {m2:5.2f}")


if __name__ == "__main__":
    main()