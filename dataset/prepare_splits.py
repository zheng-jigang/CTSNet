# -*- coding: utf-8 -*-
"""Build the identity-disjoint train / val / test splits that ship in this
directory.

Why the splits were rebuilt: in the earlier working directory the ``val.txt``
and ``test.txt`` files were byte-identical, i.e. model selection was done on
the test set. Every split here is generated per identity, so no palm appears in
two splits.

Policy (stratified by class, shuffled inside a class, labels remapped to
0..C-1):
    n >= 10      val = max(2, round(0.10n)), test = max(2, round(0.10n)), rest train
    5 <= n < 10  val = 1, test = 1
    n == 4       2 / 1 / 1
    n == 3       1 / 1 / 1
    n < 3        dropped (too few images to train and evaluate on)

Usage:
    python prepare_splits.py                    # all datasets
    python prepare_splits.py --datasets Tongji PolyU
    python prepare_splits.py --force            # overwrite existing splits
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root

import config as C


def per_class_counts(n: int):
    """返回 (n_train, n_val, n_test)。"""
    p = C.SPLIT_POLICY
    if n >= 10:
        n_val = max(p["min_big"], int(round(p["val_ratio"] * n)))
        n_test = max(p["min_big"], int(round(p["test_ratio"] * n)))
        n_train = n - n_val - n_test
        if n_train < 1:                       # 极端小样本兜底
            n_val = n_test = 1
            n_train = n - 2
        return n_train, n_val, n_test
    if n >= 5:
        return n - 1 - p["small_test"], p["small_val"], p["small_test"]
    return None


def build_one(name, force=False):
    cfg = C.DATASETS[name]
    root = Path(cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在：{root}")

    out_dir = C.DATASET_DIR / name
    if out_dir.exists() and not force:
        stats = out_dir / "stats.json"
        if stats.exists():
            print(f"[跳过] {name} 已有划分：{out_dir}")
            return json.loads(stats.read_text(encoding="utf-8"))

    exts = tuple(e.lower() for e in cfg["ext"])
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    # split_group：同一组数据集（如 polyu_multi 的四个光谱）共用同一个种子，
    # 从而“同名图像”在各数据集里落进同一个 split，便于跨光谱/跨通道公平对比
    seed_key = cfg.get("split_group", name)
    rng = random.Random(f"{C.SPLIT_POLICY['seed']}-{seed_key}")

    rows = {"train": [], "val": [], "test": []}
    label_map = []
    dropped = []
    label = 0
    for cdir in class_dirs:
        imgs = sorted([p for p in cdir.iterdir()
                       if p.is_file() and p.suffix.lower() in exts])
        if len(imgs) < C.SPLIT_POLICY["min_per_class"]:
            dropped.append((cdir.name, len(imgs)))
            continue
        split = per_class_counts(len(imgs))
        if split is None:
            dropped.append((cdir.name, len(imgs)))
            continue
        n_train, n_val, n_test = split
        shuffled = imgs[:]
        rng.shuffle(shuffled)
        parts = {
            "train": shuffled[:n_train],
            "val": shuffled[n_train:n_train + n_val],
            "test": shuffled[n_train + n_val:n_train + n_val + n_test],
        }
        for k, paths in parts.items():
            for p in paths:
                rows[k].append((str(p), label))
        label_map.append({
            "label": label, "class_dir": cdir.name, "n_total": len(imgs),
            "n_train": n_train, "n_val": n_val, "n_test": n_test,
        })
        label += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "test"):
        with open(out_dir / f"{k}.txt", "w", encoding="utf-8", newline="\n") as f:
            for path, lab in rows[k]:
                f.write(f"{path} {lab}\n")

    with open(out_dir / "label_map.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "class_dir", "n_total",
                                          "n_train", "n_val", "n_test"])
        w.writeheader()
        w.writerows(label_map)

    stats = {
        "dataset": name,
        "root": str(root),
        "num_classes": len(label_map),
        "num_images": {k: len(v) for k, v in rows.items()},
        "per_class_mode": {
            "train": max([r["n_train"] for r in label_map], default=0),
            "val": max([r["n_val"] for r in label_map], default=0),
            "test": max([r["n_test"] for r in label_map], default=0),
        },
        "dropped_classes": [{"dir": d, "n_images": n} for d, n in dropped],
        "split_policy": C.SPLIT_POLICY,
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[完成] {name}: {stats['num_classes']} 类  "
          f"train={stats['num_images']['train']} "
          f"val={stats['num_images']['val']} test={stats['num_images']['test']} "
          f"(丢弃 {len(dropped)} 类)")
    return stats


def main():
    ap = argparse.ArgumentParser("生成三段划分")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="数据集名，默认全部；可选 " + ", ".join(C.DATASETS))
    ap.add_argument("--force", action="store_true", help="覆盖已有划分")
    args = ap.parse_args()
    names = args.datasets or list(C.DATASETS)
    C.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for n in names:
        build_one(n, force=args.force)


if __name__ == "__main__":
    main()
