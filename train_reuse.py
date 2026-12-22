# -*- coding: utf-8 -*-
"""
训练入口：复用 01_code\\train.py（不复制训练逻辑，不改它的源码）

做法：把 train.py 当模块载入，只替换它的 build_model（改成从 model/ 注册表取），
再按原样参数触发它自己的 __main__ 块 —— 优化器、余弦退火、早停、
best.pth/last.pth、曲线绘制全部是原实现。

权重落盘：model/ablation/<方案>/weights/<数据集>_weights/<方案>_s<seed>/（外部基线在 model/<方案>/）

用法：
    python train_reuse.py --scheme ctsnet_orig --dataset Tongji --seed 0
    python train_reuse.py --scheme ctsnet_all_first --dataset COEP --epochs 2
"""
import argparse

import config as C
import compat
import model


def install_progress(mod, total_epochs, enabled=True):
    """提升 train.py 自带 tqdm 的可读性：进度条上加 "ep 7/80"。

    train.py 第 25 行 `from tqdm import tqdm`、119 行 `pbar = tqdm(loader, desc="Train")`，
    本身就有进度条；这里只替换它的全局 tqdm 函数换掉 desc 文案，源码不动。
    若哪天 train.py 的 tqdm 被删掉（mod 里没有 tqdm），退回给 DataLoader 套一层。
    """
    if not enabled:
        return "off"
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        print("[train] 没装 tqdm（pip install tqdm），无进度条")
        return "missing"

    state = {"ep": 0}

    def shim(iterable=None, *a, **kw):
        desc = str(kw.get("desc", "")).strip().lower()
        if desc.startswith("train"):
            state["ep"] += 1
            kw["desc"] = f"ep {state['ep']:>3}/{total_epochs} train"
        elif desc.startswith("val"):
            kw["desc"] = f"ep {state['ep']:>3}/{total_epochs}   val"
        kw.setdefault("ncols", 110)
        kw.setdefault("leave", False)
        kw.setdefault("mininterval", 0.5)
        return _tqdm(iterable, *a, **kw)

    if hasattr(mod, "tqdm"):
        mod.tqdm = shim
        return "augmented"

    # 兜底：train.py 里没有 tqdm 了，就在 DataLoader 层加
    base = mod.DataLoader

    class TqdmLoader(base):
        def __iter__(self):
            it = super().__iter__()
            is_train = bool(getattr(self, "shuffle", False))
            if is_train:
                state["ep"] += 1
            desc = f"ep {state['ep']:>3}/{total_epochs} " + ("train" if is_train else "  val")
            return _tqdm(it, total=len(self), desc=desc, ncols=110, leave=False, mininterval=0.5)

    mod.DataLoader = TqdmLoader
    return "injected"


def num_classes_of(dataset: str) -> int:
    path = C.split_dir(dataset) / "label_map.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}，先跑 dataset/prepare_splits.py")
    with open(path, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def main():
    ap = argparse.ArgumentParser("训练包装器")
    ap.add_argument("--scheme", "--exp", dest="scheme", required=True,
                    help="方案名，如 ctsnet_orig / ctsnet_l1m1s1 / fusion_mlp / compnet")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=10, help="早停 patience")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-tqdm", action="store_true", help="关掉进度条")
    ap.add_argument("--tag", default=None,
                    help="运行标签：写进权重目录名（<scheme>_<tag>_s<seed>），用于同方案多配方对比")
    args = ap.parse_args()

    ds, scheme = args.dataset, args.scheme
    for split in ("train", "val"):
        p = C.split_dir(ds) / f"{split}.txt"
        if not p.exists():
            raise FileNotFoundError(f"缺少划分文件 {p}，先跑 dataset/prepare_splits.py")

    n_cls = num_classes_of(ds)
    compat.set_seed(args.seed)

    mod = compat.load_original_train()
    orig_build = mod.build_model                        # 保留原基线分发逻辑

    def build(name, nc):
        net = model.get_model(scheme, nc)               # 注册表方案优先
        # 基线（compnet/ccnet/sf2net/resnet18...）走 train.py 原工厂。
        # 注意必须传 scheme 而不是 name：train.py 传进来的 name 是运行名 "compnet_s0"。
        return net if net is not None else orig_build(scheme, nc)

    mod.build_model = build

    run_tag = f"{scheme}_s{args.seed}" if not args.tag else f"{scheme}_{args.tag}_s{args.seed}"
    argv = [
        "train.py",
        "--dataset", f"{ds}_weights",
        "--model", run_tag,
        "--train-txt", str(C.split_dir(ds) / "train.txt"),
        "--val-txt", str(C.split_dir(ds) / "val.txt"),
        "--num-classes", str(n_cls),
        "--weight-root", str(C.weights_root(scheme)),
        "--batch-size", str(args.batch_size or C.TRAIN_ARGS["batch_size"]),
        "--epochs", str(args.epochs or C.TRAIN_ARGS["epochs"]),
        "--lr", str(args.lr or C.TRAIN_ARGS["lr"]),
        "--weight-decay", str(C.TRAIN_ARGS["weight_decay"]),
        "--device", args.device,
        "--patience", str(args.patience),
    ]
    print(f"[train] {scheme} / {ds}  classes={n_cls}  epochs={argv[argv.index('--epochs') + 1]}")
    print(f"[train] 权重目录 {C.run_dir(scheme, ds, args.seed)}")
    total_ep = int(argv[argv.index("--epochs") + 1])
    mode = install_progress(mod, total_ep, enabled=not args.no_tqdm)
    print(f"[train] 进度条 {mode}（Train/Val 每批刷新，带 ep x/{total_ep}）")
    compat.run_original_main(mod, argv)
    print("[train] 完成")


if __name__ == "__main__":
    main()