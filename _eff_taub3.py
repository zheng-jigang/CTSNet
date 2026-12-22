# -*- coding: utf-8 -*-
"""Efficiency measurement (parameters, MACs, latency) on the released checkpoints."""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import config as C          # noqa: E402
import compat               # noqa: E402
import model as MR           # noqa: E402

compat.prepare()
from profile_eff import MACCounter   # noqa: E402

SCHEME = "ctsnet_vit128_w2048_taub3"
CK = ROOT / "model" / "ablation" / SCHEME / "weights" / "Tongji_weights" / f"{SCHEME}_t1_s0" / "ckpts" / "best.pth"

ncls = sum(1 for _ in open(C.split_dir("Tongji") / "label_map.csv", encoding="utf-8")) - 1
net = MR.get_model(SCHEME, ncls)
sd = torch.load(CK, map_location="cpu", weights_only=False)
net.load_state_dict(sd["model"], strict=True)
net = net.cuda().eval()

params = sum(p.numel() for p in net.parameters()) / 1e6
x1 = torch.randn(1, 1, 128, 128).cuda()
c = MACCounter(); c.attach(net)
with torch.no_grad():
    net(x1)
c.detach()
macs = c.total / 1e9

lat = []
with torch.no_grad():
    for _ in range(3):
        for _ in range(10):
            net(x1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(150):
            net(x1)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) / 150 * 1000)

with torch.no_grad():
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    net(x1)
    m1 = torch.cuda.max_memory_allocated() / 1024 ** 2
    xb = torch.randn(32, 1, 128, 128).cuda()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    net(xb)
    mb = torch.cuda.max_memory_allocated() / 1024 ** 2

    thr = []
    for _ in range(3):
        for _ in range(3):
            net(xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            net(xb)
        torch.cuda.synchronize()
        thr.append(32 * 20 / (time.perf_counter() - t0))

r = dict(params=round(params, 3), macs=round(macs, 3), latency=round(sorted(lat)[1], 2),
         mem1=round(m1, 1), mem32=round(mb, 1), throughput=round(sorted(thr)[1], 0),
         tau=round(float(torch.nn.functional.softplus(net.log_tau) + 0.05), 4),
         bias=[round(float(v), 4) for v in net.aca_bias.detach().cpu()])
print(json.dumps(r, ensure_ascii=False))
(ROOT / "reports" / "efficiency_taub3.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
print("saved reports/efficiency_taub3.json")