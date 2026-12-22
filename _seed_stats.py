# -*- coding: utf-8 -*-
"""由 reports/tau_seeds.csv 汇总多 seed 统计量。"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "reports" / "tau_seeds.csv").open(encoding="utf-8")))
seeds = sorted({int(r["seed"]) for r in rows})

print("== 闭集（src==dst）")
for cell in ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]:
    v = [(float(r["rank1"]), float(r["eer"])) for r in rows
         if r["src"] == cell and r["dst"] == cell]
    if not v:
        continue
    v.sort(key=lambda t: 0)
    r1 = [a for a, _ in v]
    eer = [b for _, b in v]
    print(f"{cell:6s} R1 {min(r1):.2f}-{max(r1):.2f} mean {st.mean(r1):.2f} sd {st.stdev(r1):.2f} | "
          f"EER {min(eer):.2f}-{max(eer):.2f} mean {st.mean(eer):.2f} sd {st.stdev(eer):.2f}")

print("\n== 跨库（每 seed 的 20 格均值，若有 5 源）")
for s in seeds:
    sel = [r for r in rows if int(r["seed"]) == s and r["src"] != r["dst"]]
    if not sel:
        continue
    r1 = st.mean(float(r["rank1"]) for r in sel)
    eer = st.mean(float(r["eer"]) for r in sel)
    print(f"seed{s}: {len(sel)} 格  R1 {r1:.2f}  EER {eer:.2f}")
for label, cond in [("8 格（Tongji+COEP）", ("Tongji", "COEP")), ("20 格", None)]:
    vals = []
    for s in seeds:
        sel = [r for r in rows if int(r["seed"]) == s and r["src"] != r["dst"]
               and (cond is None or r["src"] in cond)]
        if not sel:
            continue
        vals.append((st.mean(float(r["rank1"]) for r in sel),
                     st.mean(float(r["eer"]) for r in sel), len(sel)))
    if not vals:
        continue
    r1s = [v[0] for v in vals]
    es = [v[1] for v in vals]
    print(f"{label}: n={vals[0][2]} 格/seed  R1 {min(r1s):.2f}-{max(r1s):.2f} "
          f"mean {st.mean(r1s):.2f} sd {st.stdev(r1s):.2f} | EER {min(es):.2f}-{max(es):.2f} "
          f"mean {st.mean(es):.2f} sd {st.stdev(es):.2f}")

print("\n== 逐格三 seed 极差")
for src in ["Tongji", "COEP"]:
    for dst in ["CASIA", "IITD", "PolyU", "COEP", "Tongji"]:
        if dst == src:
            continue
        v = [(float(r["rank1"]), float(r["eer"])) for r in rows
             if r["src"] == src and r["dst"] == dst]
        r1 = [a for a, _ in v]
        eer = [b for _, b in v]
        print(f"{src}->{dst:6s} R1 {min(r1):.2f}-{max(r1):.2f} (s0 {r1[0]:.2f}) | "
              f"EER {min(eer):.2f}-{max(eer):.2f} (s0 {eer[0]:.2f})")

print("\n== tau 值")
import torch, sys
sys.path.insert(0, str(ROOT)); import compat, model as MR  # noqa
compat.prepare()
import torch.nn.functional as F
for ds in ["Tongji", "COEP"]:
    for s in seeds:
        p = ROOT / "model" / "ablation" / "ctsnet_vit128_w2048_tau" / "weights" / f"{ds}_weights" / f"ctsnet_vit128_w2048_tau_t1_s{s}" / "ckpts" / "best.pth"
        sd = torch.load(p, map_location="cpu", weights_only=False)
        st_dict = sd.get("state_dict", sd.get("model", sd))
        lt = st_dict.get("log_tau")
        if lt is None:
            print(f"{ds} s{s}: no log_tau")
            continue
        print(f"{ds} s{s}: tau={float(F.softplus(lt)+0.05):.4f}")