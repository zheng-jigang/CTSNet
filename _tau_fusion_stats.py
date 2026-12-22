# -*- coding: utf-8 -*-
"""tau 版融合统计量（轻量，只跑闭集前向）：支路均值/范数/权重/幅值占比/熵。"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C                      # noqa: E402
import compat                           # noqa: E402
import model as MR                      # noqa: E402
compat.prepare()
from evaluate import make_loader        # noqa: E402

SCHEME = "ctsnet_vit128_w2048_tau"
CK = ROOT / "model" / "ablation" / SCHEME / "weights"


def n_classes(ds):
    with open(C.split_dir(ds) / "label_map.csv", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1


def run(ds):
    net = MR.get_model(SCHEME, n_classes(ds))
    p = CK / f"{ds}_weights" / f"{SCHEME}_t1_s0" / "ckpts" / "best.pth"
    st = torch.load(p, map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"] if "model" in st else st, strict=True)
    net = net.cuda().eval()

    store, handles = {}, []
    for i, nm in enumerate(["fc1", "fc2", "fc3"]):
        def mk(i):
            def h(mod, inp, out):
                store.setdefault("b", {})[i] = out.detach()
            return h
        handles.append(getattr(net, nm).register_forward_hook(mk(i)))
    B = {i: [] for i in range(3)}
    ld = make_loader(C.split_dir(ds) / "test.txt", (128, 128), None, None, batch_size=32)
    with torch.no_grad():
        for x, _ in ld:
            x = x.cuda()
            net.get_embedding(x)
            for i in range(3):
                B[i].append(store["b"][i].cpu())
    for h in handles:
        h.remove()

    cols = {i: torch.cat(B[i]) for i in range(3)}
    stacked = torch.stack([cols[0], cols[1], cols[2]], dim=1)
    tau = float(F.softplus(net.log_tau) + 0.05)
    print(f"\n=== {ds}  learned tau = {tau:.4f} ===")
    for tv in (1.0, tau):
        Wall = F.softmax(stacked.mean(dim=-1) / tv, dim=-1)
        wm = Wall.mean(0)
        norm = {i: cols[i].norm(dim=1).mean().item() for i in range(3)}
        amp = {i: wm[i].item() * norm[i] for i in range(3)}
        tot = sum(amp.values())
        ent = (-(Wall.clamp_min(1e-12).log() * Wall).sum(1).mean().item()
               / torch.log(torch.tensor(3.0)).item())
        print(f"  tau={tv:.4f}: w = {[round(float(v),4) for v in wm]}  "
              f"std {Wall.std(0).mean():.5f}  H_norm {ent:.4f}  "
              f"share {[round(amp[i]/tot*100,1) for i in range(3)]}")
    wm = F.softmax(stacked.mean(dim=-1) / tau, dim=-1).mean(0)
    norm = {i: cols[i].norm(dim=1).mean().item() for i in range(3)}
    for i, nm in enumerate(["L", "M", "S"]):
        print(f"  {nm}: mean {cols[i].mean():+.4f}  sigma {cols[i].std(dim=0).mean():.4f}  "
              f"|f| {norm[i]:8.3f}  w {wm[i]:.4f}")
    print(f"  norm ratios {[round(norm[i]/min(norm.values()),1) for i in range(3)]}")


if __name__ == "__main__":
    for d in (sys.argv[1:] or ["Tongji"]):
        run(d)