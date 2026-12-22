"""Scheme-aware wrapper around :mod:`train`.

``train.py`` expects a single run name; this wrapper maps a scheme (for example
``ctsnet_vit128_w2048`` or ``compnet``) plus a dataset and a seed onto the
weight directory layout used by the evaluation scripts, and forwards everything
else to ``train.main`` unchanged.

Typical use::

    python train_reuse.py --scheme ctsnet_vit128_w2048 --dataset Tongji --seed 0
    python train_reuse.py --scheme compnet --dataset COEP --epochs 2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
import train as trainer  # noqa: E402


def num_classes_of(dataset: str) -> int:
    """Number of identities in a dataset, read from its label map."""
    path = C.split_dir(dataset) / "label_map.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run dataset/prepare_splits.py first")
    with open(path, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def main():
    ap = argparse.ArgumentParser("Training wrapper")
    ap.add_argument("--scheme", "--exp", dest="scheme", required=True,
                    help="scheme name, e.g. ctsnet_vit128_w2048 / compnet")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-tqdm", action="store_true",
                    help="kept for compatibility; non-TTY runs already log one line per 10%%")
    ap.add_argument("--tag", default=None,
                    help="run tag appended to the weight directory (<scheme>_<tag>_s<seed>)")
    ap.add_argument("--aug", default="paper",
                    help="training-time augmentation recipe (see augment.py)")
    args = ap.parse_args()

    dataset, scheme = args.dataset, args.scheme
    for split in ("train", "val"):
        path = C.split_dir(dataset) / f"{split}.txt"
        if not path.exists():
            raise FileNotFoundError(f"missing split {path}; run dataset/prepare_splits.py first")

    run_tag = f"{scheme}_s{args.seed}" if not args.tag else f"{scheme}_{args.tag}_s{args.seed}"
    weight_root = C.weights_root(scheme)
    weight_root.mkdir(parents=True, exist_ok=True)

    print(f"[train] {scheme} / {dataset}  tag={run_tag}")
    print(f"[train] checkpoint dir {C.run_dir(scheme, dataset, args.seed)}")

    argv = [
        "--dataset", f"{dataset}_weights",
        "--model", run_tag,
        "--train-txt", str(C.split_dir(dataset) / "train.txt"),
        "--val-txt", str(C.split_dir(dataset) / "val.txt"),
        "--num-classes", str(num_classes_of(dataset)),
        "--weight-root", str(weight_root),
        "--batch-size", str(args.batch_size or C.TRAIN_ARGS["batch_size"]),
        "--epochs", str(args.epochs or C.TRAIN_ARGS["epochs"]),
        "--lr", str(args.lr or C.TRAIN_ARGS["lr"]),
        "--weight-decay", str(C.TRAIN_ARGS["weight_decay"]),
        "--device", args.device,
        "--patience", str(args.patience),
        "--aug", args.aug,
    ]

    original_build = trainer.build_model

    def build(scheme_name, num_classes):
        # ``train.py`` passes the run name ("compnet_s0"), so resolve the scheme.
        return original_build(scheme, num_classes)

    trainer.build_model = build
    trainer.main(argv)
    print(f"[train] finished, checkpoints in {C.weight_dir(scheme, dataset) / run_tag}")


if __name__ == "__main__":
    main()