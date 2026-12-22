"""Training entry point shared by all models in this repository.

CTSNet variants are resolved through the registry in ``model/__init__.py``;
the re-implemented baselines are resolved through the same registry or, for
the legacy modules, through the small factory at the bottom of this file.
Optimiser, schedule, input pipeline, early-stopping rule and checkpoint
layout are identical for every model.

Typical use::

    python train.py --dataset Tongji_weights --model ctsnet_vit128_w2048_s0 \
        --train-txt dataset/Tongji/train.txt --val-txt dataset/Tongji/val.txt \
        --num-classes 600 --weight-root model/ablation/ctsnet_vit128_w2048/weights
"""

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: curves are written to disk, never shown
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import model as model_registry  # noqa: E402
from PalmprintDataset import PalmprintDataset  # noqa: E402
from augment import AUG_CHOICES, AUG_PAPER, build_eval_transform, build_train_transform  # noqa: E402

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------- CLI
def get_args(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser("Palmprint recognition training")
    parser.add_argument("--dataset", type=str, required=True,
                        help="dataset folder name under the weight root")
    parser.add_argument("--model", type=str, required=True,
                        help="run name; also the checkpoint directory name")
    parser.add_argument("--train-txt", type=str, required=True)
    parser.add_argument("--val-txt", type=str, required=True)
    parser.add_argument("--num-classes", type=int, default=600)
    parser.add_argument("--weight-root", type=str, default="./weights")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--img-size", type=int, nargs=2, default=[128, 128])
    parser.add_argument("--resume", type=str, default=None,
                        help="checkpoint to resume from")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--patience", type=int, default=10,
                        help="early-stopping patience on validation accuracy")
    parser.add_argument("--aug", type=str, default=AUG_PAPER, choices=AUG_CHOICES,
                        help="training-time augmentation recipe")
    return parser.parse_args(argv)


# ------------------------------------------------------------------ model
def build_model(name, num_classes):
    """Build a model by scheme name.

    The registry covers CTSNet variants and the baselines that were ported into
    ``model/``; anything else raises, so a typo never trains the wrong network.
    """
    net = model_registry.get_model(name, num_classes)
    if net is not None:
        return net

    # Legacy baseline modules that are not registered by name.
    key = name.split("_s")[0]
    if key == "ccnet":
        from model.CCNet import ccnet
        return ccnet(num_classes)
    if key == "compnet":
        from model.CompNet import CompNet
        return CompNet(num_classes)
    if key == "sf2net":
        from model.sf2net import SF2Net
        return SF2Net(num_classes)
    if key == "resnet18":
        from model.cnn import ResNet18
        return ResNet18(num_classes=num_classes)
    if key == "vgg16":
        from model.cnn import VGG16
        return VGG16(num_classes=num_classes)
    if key == "co3net":
        from model.co3net.model import build as build_co3net
        return build_co3net(num_classes)
    raise NotImplementedError(f"model {name} not supported")


# ------------------------------------------------------------------- utils
def write_log(log_path, text):
    """Append a line to the run log and echo it to stdout."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text, flush=True)


def plot_curves(epochs_list, train_loss_list, val_loss_list, val_acc_list, lr_list, save_dir):
    """Write loss / accuracy / learning-rate curves next to the checkpoints."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    ax1, ax2 = axes

    ax1.plot(epochs_list, train_loss_list, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs_list, val_loss_list, label="Val Loss", marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_list, val_acc_list, label="Val Acc", color="orange", marker="o", markersize=3)
    ax2_twin = ax2.twinx()
    ax2_twin.plot(epochs_list, lr_list, label="LR", color="green", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2_twin.set_ylabel("Learning Rate")
    ax2.set_title("Val Acc & LR Curve")
    ax2.legend(loc="upper left")
    ax2_twin.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()


_EPOCH_STATE = {"ep": 0, "total": 0}


def _ep_tag(desc):
    """Prefix a progress bar with the current epoch."""
    if _EPOCH_STATE["ep"]:
        return f"ep {_EPOCH_STATE['ep']:>3}/{_EPOCH_STATE['total']} {desc.lower()}"
    return desc


class _LogPbar:
    """Line-based progress bar for non-TTY output (training logs).

    tqdm rewrites one line with ``\\r``, which leaves only the final 100 % line
    in a redirected log. This variant prints one line per 10 % instead, so the
    log can be followed with ``Get-Content -Wait`` / ``tail -f``.
    """

    def __init__(self, loader, desc, total, every=None):
        self._it = iter(loader)
        self.desc = desc
        self.total = max(int(total), 1)
        self.every = every or max(1, self.total // 10)
        self.n = 0
        self.postfix = {}
        self.t0 = time.time()
        self._last_n = -1

    def __iter__(self):
        while True:
            try:
                batch = next(self._it)
            except StopIteration:
                self._emit()
                return
            self.n += 1
            yield batch
            if self.n % self.every == 0 or self.n == self.total:
                self._emit()

    def set_postfix(self, d=None, **kwargs):
        if isinstance(d, dict):
            self.postfix.update(d)
        self.postfix.update(kwargs)

    def _emit(self):
        if self.n == self._last_n:
            return
        self._last_n = self.n
        el = time.time() - self.t0
        rate = self.n / el if el > 0 else 0.0
        pct = 100.0 * self.n / self.total
        eta = (self.total - self.n) / rate if rate > 0 else 0.0
        filled = int(round(pct / 5.0))
        bar = "#" * filled + "." * (20 - filled)
        extra = "".join(f" {k}={v}" for k, v in self.postfix.items())
        print(f"[{_ep_tag(self.desc)}] |{bar}| {pct:5.1f}% {self.n}/{self.total} "
              f"{rate:.1f}it/s ETA {int(eta)//60:02d}:{int(eta)%60:02d}{extra}",
              flush=True)


def _make_pbar(loader, desc):
    """Use native tqdm on a TTY, the line-based bar when logging to a file."""
    if sys.stdout.isatty() and sys.stderr.isatty():
        return tqdm(loader, desc=_ep_tag(desc), leave=True, dynamic_ncols=True)
    return _LogPbar(loader, desc, len(loader))


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch and return the mean loss."""
    model.train()
    total_loss = 0.0
    pbar = _make_pbar(loader, "Train")
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits, _feat = model(imgs, labels)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / len(loader)


def val_one_epoch(model, loader, criterion, device):
    """Evaluate on the validation split and return (mean loss, top-1 accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = _make_pbar(loader, "Val")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits, _feat = model(imgs)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            correct += torch.sum(torch.argmax(logits, dim=1) == labels).item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total


# -------------------------------------------------------------------- main
def main(argv=None):
    args = get_args(argv)
    device = args.device if torch.cuda.is_available() else "cpu"

    exp_root = os.path.join(args.weight_root, args.dataset, args.model)
    ckpt_dir = os.path.join(exp_root, "ckpts")
    vis_dir = os.path.join(exp_root, "visual")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    log_path = os.path.join(exp_root, "train_log.txt")

    write_log(log_path, f"Experiment dir: {exp_root}")
    write_log(log_path, f"Model: {args.model}, Train txt: {args.train_txt}, Val txt: {args.val_txt}")
    write_log(log_path, f"Augmentation: {args.aug}")

    train_transform = build_train_transform(args.img_size, args.aug)
    val_transform = build_eval_transform(args.img_size)

    train_dataset = PalmprintDataset(txt=args.train_txt, transform=train_transform,
                                     target_size=tuple(args.img_size))
    val_dataset = PalmprintDataset(txt=args.val_txt, transform=val_transform,
                                   target_size=tuple(args.img_size))

    # Multi-process loading can dead-lock on the first batch on Windows; lower
    # the worker count with CTSNET_NUM_WORKERS=0 when that happens.
    num_workers = int(os.environ.get("CTSNET_NUM_WORKERS", 4))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    model = build_model(args.model, args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()

    # The learnable temperature of the tempered fusion (``log_tau``) must not be
    # decayed, otherwise weight decay pulls it back to 1 and the learned
    # temperature degenerates into the plain competitive aggregate. Models
    # without that parameter are unaffected.
    decay, no_decay = [], []
    for pname, pval in model.named_parameters():
        (no_decay if "log_tau" in pname else decay).append(pval)
    optimizer = optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_val_acc = -1.0
    patience = int(args.patience)
    patience_counter = 0

    if args.resume is not None and os.path.exists(args.resume):
        write_log(log_path, f"Resume from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_acc = ckpt.get("best_val_acc", best_val_acc)
        write_log(log_path, "Checkpoint loaded")

    ep_list, tr_loss_list, va_loss_list, va_acc_list, lr_list = [], [], [], [], []
    write_log(log_path, "epoch,train_loss,val_loss,val_acc,lr")

    save_dict = None
    for epoch in range(start_epoch, args.epochs + 1):
        _EPOCH_STATE["ep"] = epoch
        _EPOCH_STATE["total"] = args.epochs
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = val_one_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        ep_list.append(epoch)
        tr_loss_list.append(tr_loss)
        va_loss_list.append(va_loss)
        va_acc_list.append(va_acc)
        lr_list.append(current_lr)

        write_log(log_path, f"{epoch},{tr_loss:.6f},{va_loss:.6f},{va_acc:.6f},{current_lr:.6f}")
        write_log(log_path, f"Epoch {epoch} | TrainLoss:{tr_loss:.4f} | "
                            f"ValLoss:{va_loss:.4f} | ValAcc:{va_acc:.4f}")

        save_dict = {"model": model.state_dict(), "epoch": epoch,
                     "best_val_acc": best_val_acc}

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
            best_path = os.path.join(ckpt_dir, "best.pth")
            tmp_best = best_path + ".tmp"
            try:
                # Write to a temporary file first: a crash mid-write must not
                # truncate an existing best.pth.
                torch.save(save_dict, tmp_best)
                os.replace(tmp_best, best_path)
                write_log(log_path, f"New best val acc {best_val_acc:.4f}, save best.pth")
            except Exception as exc:  # noqa: BLE001
                write_log(log_path, f"WARNING: failed to save best.pth: {exc}")
                if os.path.exists(tmp_best):
                    os.remove(tmp_best)
        else:
            patience_counter += 1
            write_log(log_path, f"No improvement, patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                write_log(log_path, f"Early stop triggered after {patience} epochs without improvement.")
                break

    last_path = os.path.join(ckpt_dir, "last.pth")
    tmp_last = last_path + ".tmp"
    try:
        torch.save(save_dict, tmp_last)
        os.replace(tmp_last, last_path)
        write_log(log_path, f"Saved last epoch checkpoint to last.pth (epoch {save_dict['epoch']})")
    except Exception as exc:  # noqa: BLE001
        write_log(log_path, f"WARNING: failed to save last.pth: {exc}")
        if os.path.exists(tmp_last):
            os.remove(tmp_last)

    plot_curves(ep_list, tr_loss_list, va_loss_list, va_acc_list, lr_list, vis_dir)
    write_log(log_path, f"Training finished. Curves saved to {vis_dir}")


if __name__ == "__main__":
    main()