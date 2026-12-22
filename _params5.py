# -*- coding: utf-8 -*-
"""统计 18 个消融方案在 600 类下的参数量与 MAC（1x128x128）。"""
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))
import compat  # noqa: E402
import model as MR  # noqa: E402
compat.prepare()

SCHEMES = [
    "ctsnet_vit128_w2048", "ctsnet_so_l1m1s1", "ctsnet_so_l1m1s2", "ctsnet_so_l1m2s1",
    "ctsnet_so_l2m1s1", "ctsnet_so_l2m1s2", "ctsnet_so_l2m2s1", "ctsnet_so_l2m2s2",
    "ctsnet_so_novit",
    "fusion_equal_v128", "fusion_fixed_v128", "fusion_chanattn_v128", "fusion_mlp_v128",
    "ctsnet_vit128_w2048_l2", "ctsnet_vit128_w2048_tau", "ctsnet_vit128_w2048_znl",
    "ctsnet_vit128_w2048_catlin", "ctsnet_vit128_w2048_taub3",
]

out = ROOT / "reports" / "params5.csv"
rows = []
with torch.no_grad():
    for s in SCHEMES:
        try:
            net = MR.get_model(s, 600).eval()
        except Exception as e:                       # noqa: BLE001
            print(f"{s}: build failed {e}")
            continue
        p = sum(x.numel() for x in net.parameters()) / 1e6
        macs = float("nan")
        try:
            from thop import profile
            x = torch.randn(1, 3, 128, 128)
            macs = profile(net, inputs=(x,), verbose=False)[0] / 1e9
        except Exception:                            # noqa: BLE001
            pass
        rows.append([s, f"{p:.2f}", f"{macs:.3f}"])
        print(f"{s:34s} {p:8.2f}M  {macs:6.3f}G")

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "params_M", "macs_G"])
    w.writerows(rows)
print("wrote", out)