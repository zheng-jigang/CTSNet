# -*- coding: utf-8 -*-
"""第二阶段微调：从 best.pth 续训几个 epoch（低学习率余弦），只在验证准确率提升时保存 best_ft.pth

用法：
    python train_ft.py --scheme ctsnet_vit128_w2048 --dataset Tongji --epochs 12 --lr 3e-5
"""
import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C               # noqa: E402
import compat                    # noqa: E402
import model as MR               # noqa: E402

compat.prepare()
from PalmprintDataset import PalmprintDataset   # noqa: E402


def log(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser("CTSNet 第二阶段微调")
    ap.add_argument("--scheme", default="ctsnet_vit128_w2048")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init", default=None, help="从指定 ckpt 起步（默认取本 run 的 best.pth）")
    ap.add_argument("--tag", default=None, help="输出文件名后缀：best_ft_<tag>.pth")
    args = ap.parse_args()

    ds = args.dataset
    dev = args.device if torch.cuda.is_available() else "cpu"
    run_dir = C.run_dir(args.scheme, ds, args.seed)
    ckpt_dir = Path(run_dir) / "ckpts"
    src = Path(args.init) if args.init else ckpt_dir / "best.pth"
    dst = ckpt_dir / ("best_ft.pth" if not args.tag else f"best_ft_{args.tag}.pth")
    if not src.exists():
        raise FileNotFoundError(f"缺少 {src}")

    logf = ROOT / "reports" / f"finetune_{ds}{('_' + args.tag) if args.tag else ''}.log"
    if logf.exists():
        logf.unlink()
    log(logf, f"=== fine-tune {args.scheme} / {ds} lr={args.lr} epochs={args.epochs} ===")
    log(logf, "epoch,train_loss,val_loss,val_acc,lr")

    n_cls = len({ln.split()[1] for ln in open(C.split_dir(ds) / "train.txt", encoding="utf-8") if ln.strip()})
    compat.set_seed(args.seed)
    net = MR.get_model(args.scheme, n_cls).to(dev)

    ck = torch.load(src, map_location=dev, weights_only=False)
    net.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    log(logf, f"loaded {src} (epoch {ck.get('epoch')}, best_val {ck.get('best_val_acc')})")

    tf_tr = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    tf_va = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    tr = PalmprintDataset(txt=str(C.split_dir(ds) / "train.txt"), transform=tf_tr, target_size=(128, 128))
    va = PalmprintDataset(txt=str(C.split_dir(ds) / "val.txt"), transform=tf_va, target_size=(128, 128))
    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    crit = nn.CrossEntropyLoss()
    dec, nodec = [], []
    for n, p in net.named_parameters():
        (nodec if "log_tau" in n else dec).append(p)
    opt = optim.AdamW([{"params": dec, "weight_decay": C.TRAIN_ARGS["weight_decay"]},
                       {"params": nodec, "weight_decay": 0.0}], lr=args.lr)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = -1.0
    bad = 0
    for ep in range(1, args.epochs + 1):
        net.train()
        tot = 0.0
        for imgs, labels in trl:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            logits, _ = net(imgs, labels)
            loss = crit(logits, labels)
            loss.backward()
            opt.step()
            tot += loss.item()
        tl = tot / len(trl)

        net.eval()
        vl, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val:
                imgs, labels = imgs.to(dev), labels.to(dev)
                logits, _ = net(imgs)
                vl += crit(logits, labels).item()
                correct += (logits.argmax(1) == labels).sum().item()
                n += labels.size(0)
        vl /= len(val)
        acc = correct / n
        lr_now = opt.param_groups[0]["lr"]
        sch.step()
        log(logf, f"{ep},{tl:.6f},{vl:.6f},{acc:.6f},{lr_now:.6f}")

        if acc > best:
            best = acc
            bad = 0
            tmp = str(dst) + ".tmp"
            torch.save({"model": net.state_dict(), "epoch": ep, "best_val_acc": acc,
                        "stage": "ft", "src": str(src)}, tmp)
            os.replace(tmp, dst)
            log(logf, f"  new best {acc:.4f} -> {dst.name}")
        else:
            bad += 1
            if bad >= args.patience:
                log(logf, f"  early stop (patience {args.patience})")
                break

    log(logf, f"=== done, best val {best:.4f} ===")


if __name__ == "__main__":
    main()